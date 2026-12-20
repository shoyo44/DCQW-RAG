"""End-to-end Q1 KGQA benchmark runner for local CPU (lexical) and Kaggle 2xT4 GPU (dense).

Example (Local CPU):
  python experiments/kaggle_runner.py --triples data/metaqa/kb.tsv --queries data/metaqa/eval_2hop.jsonl --scorer lexical --limit 200

Example (Kaggle 2xT4 GPU):
  python experiments/kaggle_runner.py --triples data/metaqa/kb.tsv --queries data/metaqa/eval_3hop.jsonl --scorer dense --model BAAI/bge-small-en-v1.5 --limit 1000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Set

import numpy as np

from dcqw_rag.baselines import (
    baseline_blind_damped_dcqw,
    baseline_cosine_similarity,
    baseline_pcst_proxy,
    baseline_ppr,
    baseline_query_aware_spreading_activation,
    baseline_query_conditioned_ppr,
    baseline_symmetric_oqw,
    baseline_undamped_dcqw,
    baseline_unitary_ctqw,
)
from dcqw_rag.encoders import LexicalTFIDFScorer, SemanticScorer, SentenceTransformerScorer
from dcqw_rag.graph import DirectedKG, extract_query_subgraph
from dcqw_rag.metrics import (
    directional_violation_rate,
    hub_dominance_mass,
    mrr_score,
    ndcg_at_k,
    paired_bootstrap_test,
    rank_tie_rate,
    recall_at_k,
)
from dcqw_rag.operators import DCQWConfig
from dcqw_rag.rag_pipeline import build_compressed_context
from dcqw_rag.solvers import solve_krylov_resolvent, solve_mc_trajectories


def load_tsv_kg(triples_path: Path) -> DirectedKG:
    kg = DirectedKG()
    with triples_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                kg.add_edge(parts[0], parts[1], parts[2])
    return kg


def load_jsonl_queries(queries_path: Path, limit: int | None = None) -> List[dict]:
    items = []
    with queries_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            items.append(json.loads(line))
            if limit is not None and len(items) >= limit:
                break
    return items


def run_benchmark(
    kg: DirectedKG,
    queries: List[dict],
    scorer: SemanticScorer,
    max_hops: int = 4,
    max_nodes: int = 300,
    run_mc: bool = False,
    out_path: Path = Path("results/kgqa_benchmark_results.json"),
) -> dict:
    cfg_res = DCQWConfig(omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5, beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.0, norm_degree=False, semantic_prior=0.25, query_gated=True)
    cfg_mc = DCQWConfig(omega=0.22, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5, beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.25, norm_degree=False, semantic_prior=0.25, query_gated=True)
    cfg_no_phase = DCQWConfig(omega=0.0, eta_0=0.20, theta_max=0.0, v_pot=1.5, beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.0, norm_degree=False, semantic_prior=0.25, query_gated=True)
    cfg_no_vpot = DCQWConfig(omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=0.0, beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.0, norm_degree=False, semantic_prior=0.25, query_gated=True)
    cfg_no_hub = DCQWConfig(omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5, beta=0.35, mu_hub=0.0, d_0=1, lambda_0=0.0, norm_degree=False, semantic_prior=0.25, query_gated=True)

    methods = [
        "DCQW-Resolvent",
        "Query-Cond-PPR",
        "Plain-Cosine",
        "DCQW-NoPhase",
        "DCQW-NoPotential",
        "DCQW-NoHubDamp",
        "Classical-PPR-Dir",
        "Classical-PPR-Sym",
        "Unitary-CTQW",
        "Symmetric-OQW",
        "Undamped-DCQW",
        "Blind-Damped-DCQW",
        "Query-Aware-SA",
        "PCST-Proxy",
    ]
    if run_mc:
        methods.insert(1, "DCQW-MC-Hybrid")

    records: Dict[str, Dict[str, List[float]]] = {
        m: {"r1": [], "r5": [], "r10": [], "mrr": [], "ndcg5": [], "ties": [], "hub": [], "dir_viol": [], "ms": []}
        for m in methods
    }

    sample_contexts = []
    evaluated = 0
    for q_idx, item in enumerate(queries):
        seeds_map = {s: 1.0 for s in item["seeds"] if s in kg.node_to_idx}
        if not seeds_map:
            continue

        # 1. Extract structural candidate subgraph first
        raw_subg = extract_query_subgraph(
            kg,
            seed_scores=seeds_map,
            max_hops=max_hops,
            max_nodes=max_nodes,
            include_reverse_in_bfs=True,
        )
        edge_triples = [(raw_subg.node_ids[e.u], e.rel, raw_subg.node_ids[e.v]) for e in raw_subg.edges]
        node_align_map, edge_score_map = scorer.score_edges_and_nodes(item["question"], raw_subg.node_ids, edge_triples)

        # Attach semantic scores in-place
        raw_subg.node_align = np.array([node_align_map[nid] for nid in raw_subg.node_ids], dtype=np.float64)
        for e in raw_subg.edges:
            fwd, bwd = edge_score_map[(raw_subg.node_ids[e.u], e.rel, raw_subg.node_ids[e.v])]
            e.fwd_score = fwd
            e.bwd_score = bwd

        id_to_loc = {nid: i for i, nid in enumerate(raw_subg.node_ids)}
        positives: Set[int] = {id_to_loc[a] for a in item["answers"] if a in id_to_loc}
        if not positives:
            continue

        evaluated += 1
        seeds = set(np.nonzero(raw_subg.seed_vec > 0)[0].tolist())
        cands = [i for i in range(raw_subg.num_nodes) if i not in seeds]

        def _eval(name: str, fn) -> np.ndarray:
            t0 = time.perf_counter()
            scores = fn()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            records[name]["r1"].append(recall_at_k(scores, positives, k=1, exclude=seeds))
            records[name]["r5"].append(recall_at_k(scores, positives, k=5, exclude=seeds))
            records[name]["r10"].append(recall_at_k(scores, positives, k=10, exclude=seeds))
            records[name]["mrr"].append(mrr_score(scores, positives, exclude=seeds))
            records[name]["ndcg5"].append(ndcg_at_k(scores, positives, k=5, exclude=seeds))
            records[name]["ties"].append(rank_tie_rate(scores, cands))
            records[name]["hub"].append(hub_dominance_mass(scores, raw_subg, top_frac=0.1))
            records[name]["dir_viol"].append(directional_violation_rate(scores, raw_subg, k=5))
            records[name]["ms"].append(dt_ms)
            return scores

        dcqw_scores = _eval("DCQW-Resolvent", lambda: solve_krylov_resolvent(raw_subg, cfg_res))
        _eval("Query-Cond-PPR", lambda: baseline_query_conditioned_ppr(raw_subg, cfg_res, directed=True))
        _eval("Plain-Cosine", lambda: baseline_cosine_similarity(raw_subg))
        _eval("DCQW-NoPhase", lambda: solve_krylov_resolvent(raw_subg, cfg_no_phase))
        _eval("DCQW-NoPotential", lambda: solve_krylov_resolvent(raw_subg, cfg_no_vpot))
        _eval("DCQW-NoHubDamp", lambda: solve_krylov_resolvent(raw_subg, cfg_no_hub))
        if run_mc:
            _eval("DCQW-MC-Hybrid", lambda: solve_mc_trajectories(raw_subg, cfg_mc, n_trajectories=128, seed=42 + q_idx))
        _eval("Classical-PPR-Dir", lambda: baseline_ppr(raw_subg, alpha=0.18 / 1.18, directed=True))
        _eval("Classical-PPR-Sym", lambda: baseline_ppr(raw_subg, alpha=0.18 / 1.18, directed=False))
        _eval("Unitary-CTQW", lambda: baseline_unitary_ctqw(raw_subg, cfg_res, symmetric=False))
        _eval("Symmetric-OQW", lambda: baseline_symmetric_oqw(raw_subg, cfg_res, method="resolvent"))
        _eval("Undamped-DCQW", lambda: baseline_undamped_dcqw(raw_subg, cfg_res, method="resolvent"))
        _eval("Blind-Damped-DCQW", lambda: baseline_blind_damped_dcqw(raw_subg, cfg_res, method="resolvent"))
        _eval("Query-Aware-SA", lambda: baseline_query_aware_spreading_activation(raw_subg))
        _eval("PCST-Proxy", lambda: baseline_pcst_proxy(raw_subg))

        if len(sample_contexts) < 5:
            sample_contexts.append(
                {
                    "question": item["question"],
                    "answers": item["answers"],
                    "compressed_context": build_compressed_context(raw_subg, dcqw_scores),
                }
            )

    summary = {m: {k: float(np.mean(v)) if v else 0.0 for k, v in r.items()} for m, r in records.items()}
    sig = {}
    if evaluated > 1:
        ref = records["DCQW-Resolvent"]["mrr"]
        for comp in [
            "Query-Cond-PPR",
            "Plain-Cosine",
            "Classical-PPR-Dir",
            "Classical-PPR-Sym",
            "Unitary-CTQW",
            "Symmetric-OQW",
            "Undamped-DCQW",
            "Blind-Damped-DCQW",
            "Query-Aware-SA",
            "PCST-Proxy",
            "DCQW-NoPhase",
            "DCQW-NoPotential",
            "DCQW-NoHubDamp",
        ]:
            diff, lo, hi, p = paired_bootstrap_test(ref, records[comp]["mrr"])
            sig[comp] = {"delta_mrr": diff, "ci95": [lo, hi], "p": p}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"evaluated_queries": evaluated, "summary": summary, "significance_mrr": sig, "sample_contexts": sample_contexts}
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\n=== KGQA Benchmark (Evaluated={evaluated}) ===")
    for m in methods:
        s = summary[m]
        print(
            f"{m:<20} R@1={s['r1']:.3f} R@5={s['r5']:.3f} MRR={s['mrr']:.3f} "
            f"NDCG@5={s['ndcg5']:.3f} Tie%={100*s['ties']:.1f}% Hub10%={100*s['hub']:.1f}% ({s['ms']:.1f}ms)"
        )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--scorer", choices=["lexical", "dense"], default="lexical")
    parser.add_argument("--model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--max-hops", type=int, default=4)
    parser.add_argument("--max-nodes", type=int, default=300)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--run-mc", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/kgqa_benchmark_results.json"))
    args = parser.parse_args()

    kg = load_tsv_kg(args.triples)
    queries = load_jsonl_queries(args.queries, limit=args.limit)

    if args.scorer == "dense":
        scorer: SemanticScorer = SentenceTransformerScorer(model_name=args.model)
    else:
        lex = LexicalTFIDFScorer()
        lex.fit([q["question"] for q in queries] + kg.idx_to_node)
        scorer = lex

    run_benchmark(kg, queries, scorer, max_hops=args.max_hops, max_nodes=args.max_nodes, run_mc=args.run_mc, out_path=args.out)


if __name__ == "__main__":
    main()
