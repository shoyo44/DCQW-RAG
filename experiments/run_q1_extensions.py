"""Q1 Experimental Extensions Runner:
1. Subgraph coverage scaling n_q in {300, 600, 1000} using beam pruning + QAFD-RAG / HippoRAG2-PPR / GPU-PPR / Tuned-CTRW.
2. CWQ hop-stratified analysis (1-hop, 2-hop, 3-hop, 4+ hop) + GPU-vs-GPU latency decomposition.
3. Converged 512-trajectory MCWF omega > 0 sweep on CWQ (120 queries).
4. HuggingFace MetaQA-3hop / GTSQA check and evaluation if publicly accessible.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Set

import numpy as np

from dcqw_rag.baselines import (
    baseline_classical_ctrw,
    baseline_hipporag2_ppr,
    baseline_pcst_proxy,
    baseline_qafd_rag,
    baseline_query_conditioned_ppr_gpu,
)
from dcqw_rag.encoders import LexicalTFIDFScorer, SemanticScorer, SentenceTransformerScorer
from dcqw_rag.graph import DirectedKG, QuerySubgraph, SubgraphEdge, extract_query_subgraph_beam
from dcqw_rag.metrics import mrr_score, ndcg_at_k, paired_bootstrap_test, recall_at_k
from dcqw_rag.operators import DCQWConfig
from dcqw_rag.rag_pipeline import build_path_guided_context
from dcqw_rag.solvers import solve_mc_trajectories, solve_resolvent_torch
from experiments.kaggle_runner import load_jsonl_queries, load_tsv_kg


def _slice_subgraph_prefix(subg_full: QuerySubgraph, cap: int) -> QuerySubgraph:
    """Slice first `cap` nodes/edges from a beam-ordered QuerySubgraph without re-encoding."""
    if subg_full.num_nodes <= cap:
        return subg_full
    edges = [e for e in subg_full.edges if e.u < cap and e.v < cap]
    seed_vec = subg_full.seed_vec[:cap].copy()
    s = float(seed_vec.sum())
    if s > 0:
        seed_vec /= s
    return QuerySubgraph(
        node_ids=subg_full.node_ids[:cap],
        global_indices=subg_full.global_indices[:cap],
        seed_vec=seed_vec,
        seed_dist=subg_full.seed_dist[:cap].copy(),
        node_align=subg_full.node_align[:cap].copy(),
        edges=edges,
    )


def _fast_lexical_aligner(question: str):
    q_toks = set(re.findall(r"[a-z0-9]+", question.lower()))
    if not q_toks:
        return lambda _nid: 0.0

    def _align(nid: str) -> float:
        toks = set(re.findall(r"[a-z0-9]+", nid.lower().replace("_", " ")))
        if not toks:
            return 0.0
        return float(len(q_toks & toks)) / float(len(q_toks | toks))

    return _align


def run_coverage_and_hops(
    kg: DirectedKG,
    queries: List[dict],
    scorer: SemanticScorer,
    dataset_name: str,
    caps: List[int] = (300, 600, 1000),
    ctrw_rate_scale: float = 0.25,
    ctrw_eta0: float = 0.10,
    device: str = "cuda",
) -> tuple[dict, dict, List[QuerySubgraph], List[Set[int]]]:
    """Evaluate coverage scaling across caps plus hop stratification & GPU latency decomposition."""
    cfg_res = DCQWConfig(
        omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5,
        beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.0,
        norm_degree=False, semantic_prior=0.25, query_gated=True,
    )
    cfg_ctrw = replace(cfg_res, eta_0=ctrw_eta0)
    methods = [
        "DCQW-Resolvent-GPU",
        "Query-Cond-PPR-Bidir-GPU",
        "Query-Cond-CTRW-Tuned",
        "QAFD-RAG",
        "HippoRAG2-PPR",
        "PCST-Proxy",
    ]
    cap_records: Dict[int, Dict[str, Dict[str, List[float]]]] = {
        c: {m: {"r1": [], "r5": [], "r20": [], "r50": [], "mrr": [], "ndcg5": [], "ms": []} for m in methods}
        for c in caps
    }
    cap_covered = {c: 0 for c in caps}
    hop_records: Dict[int, Dict[str, Dict[str, Dict[str, List[float]]]]] = {
        c: {h: {m: {"r5": [], "mrr": []} for m in methods} for h in ("1hop", "2hop", "3hop", "4+hop")}
        for c in (300, 600) if c in caps
    }
    lat_decomp = {c: {"bge_ms": [], "dcqw_gpu_ms": [], "ppr_gpu_ms": [], "path_ms": []} for c in caps}

    mcwf_subgs: List[QuerySubgraph] = []
    mcwf_pos: List[Set[int]] = []

    max_cap = max(caps)
    for item in queries:
        seeds_map = {s: 1.0 for s in item["seeds"] if s in kg.node_to_idx}
        if not seeds_map:
            continue
        subg_max = extract_query_subgraph_beam(
            kg,
            seed_scores=seeds_map,
            max_hops=4,
            max_nodes=max_cap,
            include_reverse_in_bfs=True,
            node_aligner=_fast_lexical_aligner(item["question"]),
        )

        # Check whether gold answers appear at any cap before expensive dense encoding
        id_to_loc_max = {nid: i for i, nid in enumerate(subg_max.node_ids)}
        ans_locs = [id_to_loc_max[a] for a in item["answers"] if a in id_to_loc_max]
        if not ans_locs:
            continue

        t_enc0 = time.perf_counter()
        edge_triples = [(subg_max.node_ids[e.u], e.rel, subg_max.node_ids[e.v]) for e in subg_max.edges]
        node_align_map, edge_score_map = scorer.score_edges_and_nodes(item["question"], subg_max.node_ids, edge_triples)
        subg_max.node_align = np.array([node_align_map[nid] for nid in subg_max.node_ids], dtype=np.float64)
        for e in subg_max.edges:
            e.fwd_score, e.bwd_score = edge_score_map[(subg_max.node_ids[e.u], e.rel, subg_max.node_ids[e.v])]
        bge_ms = (time.perf_counter() - t_enc0) * 1000.0

        for c in caps:
            sg = _slice_subgraph_prefix(subg_max, c)
            id_to_loc = {nid: i for i, nid in enumerate(sg.node_ids)}
            positives = {id_to_loc[a] for a in item["answers"] if a in id_to_loc}
            if not positives:
                continue
            cap_covered[c] += 1
            seeds = set(np.nonzero(sg.seed_vec > 0)[0].tolist())
            lat_decomp[c]["bge_ms"].append(bge_ms)

            if c == 300 and len(mcwf_subgs) < 120:
                mcwf_subgs.append(sg)
                mcwf_pos.append(positives)

            solvers = {
                "DCQW-Resolvent-GPU": lambda: solve_resolvent_torch(sg, cfg_res, device=device),
                "Query-Cond-PPR-Bidir-GPU": lambda: baseline_query_conditioned_ppr_gpu(sg, cfg_res, directed=False, device=device),
                "Query-Cond-CTRW-Tuned": lambda: baseline_classical_ctrw(sg, cfg_ctrw, directed=False, normalize_rows=True, rate_scale=ctrw_rate_scale),
                "QAFD-RAG": lambda: baseline_qafd_rag(sg, cfg_res),
                "HippoRAG2-PPR": lambda: baseline_hipporag2_ppr(sg, cfg_res),
                "PCST-Proxy": lambda: baseline_pcst_proxy(sg),
            }

            min_hop = min(int(sg.seed_dist[a]) for a in positives)
            hop_bucket = "1hop" if min_hop <= 1 else ("2hop" if min_hop == 2 else ("3hop" if min_hop == 3 else "4+hop"))

            for name in methods:
                t0 = time.perf_counter()
                scores = solvers[name]()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                r1 = recall_at_k(scores, positives, k=1, exclude=seeds)
                r5 = recall_at_k(scores, positives, k=5, exclude=seeds)
                r20 = recall_at_k(scores, positives, k=20, exclude=seeds)
                r50 = recall_at_k(scores, positives, k=50, exclude=seeds)
                mrr = mrr_score(scores, positives, exclude=seeds)
                ndcg5 = ndcg_at_k(scores, positives, k=5, exclude=seeds)

                cap_records[c][name]["r1"].append(r1)
                cap_records[c][name]["r5"].append(r5)
                cap_records[c][name]["r20"].append(r20)
                cap_records[c][name]["r50"].append(r50)
                cap_records[c][name]["mrr"].append(mrr)
                cap_records[c][name]["ndcg5"].append(ndcg5)
                cap_records[c][name]["ms"].append(dt_ms)

                if c in hop_records:
                    hop_records[c][hop_bucket][name]["r5"].append(r5)
                    hop_records[c][hop_bucket][name]["mrr"].append(mrr)

                if name == "DCQW-Resolvent-GPU":
                    lat_decomp[c]["dcqw_gpu_ms"].append(dt_ms)
                    tp0 = time.perf_counter()
                    _ = build_path_guided_context(sg, scores, top_k_nodes=12, max_triples=24)
                    lat_decomp[c]["path_ms"].append((time.perf_counter() - tp0) * 1000.0)
                elif name == "Query-Cond-PPR-Bidir-GPU":
                    lat_decomp[c]["ppr_gpu_ms"].append(dt_ms)

    total_q = len(queries)
    cap_out = {}
    for c in caps:
        cov = float(cap_covered[c]) / float(max(1, total_q))
        summary = {}
        sig = {}
        ref = np.asarray(cap_records[c]["DCQW-Resolvent-GPU"]["mrr"], dtype=np.float64)
        for m in methods:
            summary[m] = {k: float(np.mean(v)) if v else 0.0 for k, v in cap_records[c][m].items()}
            summary[m]["all_query_mrr"] = summary[m]["mrr"] * cov
            summary[m]["all_query_r5"] = summary[m]["r5"] * cov
            if m != "DCQW-Resolvent-GPU" and len(ref) > 0:
                d, lo, hi, p = paired_bootstrap_test(ref, np.asarray(cap_records[c][m]["mrr"], dtype=np.float64), seed=42)
                sig[m] = {"delta_mrr": d, "ci95": [lo, hi], "p": p}
        cap_out[str(c)] = {
            "total_queries": total_q,
            "evaluated_queries": cap_covered[c],
            "coverage": cov,
            "summary": summary,
            "significance_mrr": sig,
        }

    hop_out = {}
    for c, buckets in hop_records.items():
        hop_out[str(c)] = {
            hb: {
                "count": len(buckets[hb]["DCQW-Resolvent-GPU"]["mrr"]),
                "methods": {
                    m: {k: float(np.mean(v)) if v else 0.0 for k, v in buckets[hb][m].items()}
                    for m in methods
                },
            }
            for hb in buckets
        }
    lat_out = {
        str(c): {k: float(np.mean(v)) if v else 0.0 for k, v in d.items()}
        for c, d in lat_decomp.items()
    }
    return {"dataset": dataset_name, "caps": cap_out}, {"dataset": dataset_name, "hops": hop_out, "latency_decomp_ms": lat_out}, mcwf_subgs, mcwf_pos


def run_mcwf_sweep(subgs: List[QuerySubgraph], pos_list: List[Set[int]], n_traj: int = 512) -> dict:
    """512-trajectory MCWF sweep over omega in {0.05, 0.10, 0.20} and lambda_0 in {0.0, 0.02}."""
    base_cfg = DCQWConfig(
        omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5,
        beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.0,
        norm_degree=False, semantic_prior=0.25, query_gated=True,
    )
    results = []
    # Reference omega=0 resolvent
    ref_r5, ref_mrr, ref_ndcg = [], [], []
    for sg, pos in zip(subgs, pos_list):
        seeds = set(np.nonzero(sg.seed_vec > 0)[0].tolist())
        sc = solve_resolvent_torch(sg, base_cfg, device="cuda")
        ref_r5.append(recall_at_k(sc, pos, 5, exclude=seeds))
        ref_mrr.append(mrr_score(sc, pos, exclude=seeds))
        ref_ndcg.append(ndcg_at_k(sc, pos, 5, exclude=seeds))
    results.append({
        "omega": 0.0, "lambda_0": 0.0, "n_trajectories": 0,
        "r5": float(np.mean(ref_r5)) if ref_r5 else 0.0,
        "mrr": float(np.mean(ref_mrr)) if ref_mrr else 0.0,
        "ndcg5": float(np.mean(ref_ndcg)) if ref_ndcg else 0.0,
    })

    for om in (0.05, 0.10, 0.20):
        for lam in (0.0, 0.02):
            cfg = replace(base_cfg, omega=om, lambda_0=lam)
            r5s, mrrs, ndcgs = [], [], []
            for i, (sg, pos) in enumerate(zip(subgs, pos_list)):
                seeds = set(np.nonzero(sg.seed_vec > 0)[0].tolist())
                sc = solve_mc_trajectories(sg, cfg, n_trajectories=n_traj, seed=42 + i)
                r5s.append(recall_at_k(sc, pos, 5, exclude=seeds))
                mrrs.append(mrr_score(sc, pos, exclude=seeds))
                ndcgs.append(ndcg_at_k(sc, pos, 5, exclude=seeds))
            results.append({
                "omega": om, "lambda_0": lam, "n_trajectories": n_traj,
                "r5": float(np.mean(r5s)) if r5s else 0.0,
                "mrr": float(np.mean(mrrs)) if mrrs else 0.0,
                "ndcg5": float(np.mean(ndcgs)) if ndcgs else 0.0,
            })
    return {"evaluated_queries": len(subgs), "sweep": results}


def try_hf_metaqa_or_gtsqa(scorer: SemanticScorer, limit: int = 500, device: str = "cuda") -> dict:
    """Attempt loading public MetaQA 3-hop or GTSQA from HuggingFace mirrors."""
    candidates = [
        ("rmanluo/RoG-metaqa", "test"),
        ("awesomemeta/MetaQA", "test"),
        ("GTSQA/GTSQA", "test"),
    ]
    errors = []
    try:
        from datasets import load_dataset
    except ImportError as exc:
        return {"available": False, "error": str(exc)}

    for repo_id, split in candidates:
        try:
            ds = load_dataset(repo_id, split=split)
            # Only evaluate if standard fields are present
            kg = DirectedKG()
            queries = []
            for row in ds:
                if len(queries) >= limit:
                    break
                q = row.get("question")
                seeds = row.get("q_entity") or row.get("seeds") or []
                ans = row.get("a_entity") or row.get("answers") or []
                graph = row.get("graph") or []
                if q and seeds and ans and graph:
                    for h, r, t in graph:
                        kg.add_edge(str(h), str(r), str(t))
                    queries.append({"question": q, "seeds": list(map(str, seeds)), "answers": list(map(str, ans))})
            if len(queries) >= 50:
                cov, _, _, _ = run_coverage_and_hops(kg, queries, scorer, repo_id, caps=[300], device=device)
                return {"available": True, "source": repo_id, "results": cov}
            errors.append(f"{repo_id}: unsupported schema")
        except Exception as exc:
            errors.append(f"{repo_id}: {type(exc).__name__}: {exc}")
    return {"available": False, "checked": errors}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cwq-triples", type=Path, required=True)
    parser.add_argument("--cwq-queries", type=Path, required=True)
    parser.add_argument("--webqsp-triples", type=Path, required=True)
    parser.add_argument("--webqsp-queries", type=Path, required=True)
    parser.add_argument("--scorer", choices=["lexical", "dense"], default="dense")
    parser.add_argument("--model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--caps", type=int, nargs="+", default=[300, 600, 1000])
    parser.add_argument("--mcwf-traj", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    lim = None if args.limit <= 0 else args.limit
    cwq_kg = load_tsv_kg(args.cwq_triples)
    cwq_q = load_jsonl_queries(args.cwq_queries, limit=lim)
    webqsp_kg = load_tsv_kg(args.webqsp_triples)
    webqsp_q = load_jsonl_queries(args.webqsp_queries, limit=lim)

    scorer: SemanticScorer = (
        SentenceTransformerScorer(model_name=args.model, device=args.device)
        if args.scorer == "dense"
        else LexicalTFIDFScorer()
    )

    cwq_cov, cwq_hop, mc_subgs, mc_pos = run_coverage_and_hops(
        cwq_kg, cwq_q, scorer, "cwq", caps=args.caps, ctrw_rate_scale=0.25, ctrw_eta0=0.10, device=args.device
    )
    webqsp_cov, webqsp_hop, _, _ = run_coverage_and_hops(
        webqsp_kg, webqsp_q, scorer, "webqsp", caps=args.caps, ctrw_rate_scale=0.25, ctrw_eta0=0.40, device=args.device
    )
    mcwf_res = run_mcwf_sweep(mc_subgs, mc_pos, n_traj=args.mcwf_traj)
    metaqa_res = try_hf_metaqa_or_gtsqa(scorer, limit=500, device=args.device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "q1_coverage_scaling.json").write_text(json.dumps({"cwq": cwq_cov, "webqsp": webqsp_cov}, indent=2), encoding="utf-8")
    (args.out_dir / "q1_hop_and_latency.json").write_text(json.dumps({"cwq": cwq_hop, "webqsp": webqsp_hop}, indent=2), encoding="utf-8")
    (args.out_dir / "q1_mcwf_sweep.json").write_text(json.dumps(mcwf_res, indent=2), encoding="utf-8")
    (args.out_dir / "q1_metaqa_gtsqa.json").write_text(json.dumps(metaqa_res, indent=2), encoding="utf-8")
    print("Q1_EXTENSIONS_DONE")


if __name__ == "__main__":
    main()
