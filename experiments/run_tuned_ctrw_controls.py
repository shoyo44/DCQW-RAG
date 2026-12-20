"""Dev-tuned classical CTRW & Bidirectional PPR control runner on full CWQ/WebQSP."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

from dcqw_rag.baselines import baseline_classical_ctrw, baseline_query_conditioned_ppr
from dcqw_rag.encoders import LexicalTFIDFScorer, SemanticScorer, SentenceTransformerScorer
from dcqw_rag.graph import DirectedKG, QuerySubgraph, extract_query_subgraph
from dcqw_rag.metrics import (
    mrr_score,
    ndcg_at_k,
    paired_bootstrap_test,
    rank_tie_rate,
    recall_at_k,
)
from dcqw_rag.operators import DCQWConfig
from dcqw_rag.solvers import solve_resolvent_torch
from experiments.kaggle_runner import load_jsonl_queries, load_tsv_kg


def run_tuned_controls(
    kg: DirectedKG,
    queries: List[dict],
    scorer: SemanticScorer,
    max_hops: int = 4,
    max_nodes: int = 300,
    dev_count: int = 200,
    device: str | None = None,
    out_path: Path | None = None,
) -> dict:
    """Tune CTRW (row-normalized, rate_scale & eta_0) and Bidir-PPR (eta_0) on dev, then evaluate full split."""
    cfg_res = DCQWConfig(
        omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5,
        beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.0,
        norm_degree=False, semantic_prior=0.25, query_gated=True,
    )

    # First collect scored subgraphs for dev tuning (avoid re-scoring)
    dev_items: List[Tuple[QuerySubgraph, Set[int], Set[int]]] = []
    for item in queries:
        if len(dev_items) >= dev_count:
            break
        seeds_map = {s: 1.0 for s in item["seeds"] if s in kg.node_to_idx}
        if not seeds_map:
            continue
        subg = extract_query_subgraph(kg, seed_scores=seeds_map, max_hops=max_hops, max_nodes=max_nodes, include_reverse_in_bfs=True)
        id_to_loc = {nid: i for i, nid in enumerate(subg.node_ids)}
        positives: Set[int] = {id_to_loc[a] for a in item["answers"] if a in id_to_loc}
        if not positives:
            continue
        edge_triples = [(subg.node_ids[e.u], e.rel, subg.node_ids[e.v]) for e in subg.edges]
        node_align_map, edge_score_map = scorer.score_edges_and_nodes(item["question"], subg.node_ids, edge_triples)
        subg.node_align = np.array([node_align_map[nid] for nid in subg.node_ids], dtype=np.float64)
        for e in subg.edges:
            fwd, bwd = edge_score_map[(subg.node_ids[e.u], e.rel, subg.node_ids[e.v])]
            e.fwd_score, e.bwd_score = fwd, bwd
        seeds = set(np.nonzero(subg.seed_vec > 0)[0].tolist())
        dev_items.append((subg, positives, seeds))

    best_ctrw = (1.0, 0.20, -1.0)  # (rate_scale, eta_0, dev_mrr)
    for rs in [0.25, 0.5, 1.0, 2.0, 4.0]:
        for eta in [0.10, 0.20, 0.40]:
            cfg_t = replace(cfg_res, eta_0=eta)
            mrrs = [mrr_score(baseline_classical_ctrw(sg, cfg_t, directed=False, normalize_rows=True, rate_scale=rs), pos, exclude=sd) for sg, pos, sd in dev_items]
            mean_mrr = float(np.mean(mrrs)) if mrrs else 0.0
            if mean_mrr > best_ctrw[2]:
                best_ctrw = (rs, eta, mean_mrr)

    best_bidir = (0.20, -1.0)  # (eta_0, dev_mrr)
    for eta in [0.05, 0.10, 0.20, 0.40]:
        cfg_t = replace(cfg_res, eta_0=eta)
        mrrs = [mrr_score(baseline_query_conditioned_ppr(sg, cfg_t, directed=False), pos, exclude=sd) for sg, pos, sd in dev_items]
        mean_mrr = float(np.mean(mrrs)) if mrrs else 0.0
        if mean_mrr > best_bidir[1]:
            best_bidir = (eta, mean_mrr)

    cfg_ctrw = replace(cfg_res, eta_0=best_ctrw[1])
    cfg_bidir = replace(cfg_res, eta_0=best_bidir[0])

    methods = ["DCQW-Resolvent-GPU", "Query-Cond-CTRW-Tuned", "Query-Cond-PPR-Bidir-Tuned"]
    records: Dict[str, Dict[str, List[float]]] = {
        m: {"r1": [], "r5": [], "r20": [], "r50": [], "mrr": [], "ndcg5": [], "ties": [], "ms": []}
        for m in methods
    }

    evaluated = 0
    for item in queries:
        seeds_map = {s: 1.0 for s in item["seeds"] if s in kg.node_to_idx}
        if not seeds_map:
            continue
        subg = extract_query_subgraph(kg, seed_scores=seeds_map, max_hops=max_hops, max_nodes=max_nodes, include_reverse_in_bfs=True)
        id_to_loc = {nid: i for i, nid in enumerate(subg.node_ids)}
        positives = {id_to_loc[a] for a in item["answers"] if a in id_to_loc}
        if not positives:
            continue

        edge_triples = [(subg.node_ids[e.u], e.rel, subg.node_ids[e.v]) for e in subg.edges]
        node_align_map, edge_score_map = scorer.score_edges_and_nodes(item["question"], subg.node_ids, edge_triples)
        subg.node_align = np.array([node_align_map[nid] for nid in subg.node_ids], dtype=np.float64)
        for e in subg.edges:
            fwd, bwd = edge_score_map[(subg.node_ids[e.u], e.rel, subg.node_ids[e.v])]
            e.fwd_score, e.bwd_score = fwd, bwd

        evaluated += 1
        seeds = set(np.nonzero(subg.seed_vec > 0)[0].tolist())
        cands = [i for i in range(subg.num_nodes) if i not in seeds]

        solvers = {
            "DCQW-Resolvent-GPU": lambda: solve_resolvent_torch(subg, cfg_res, device=device),
            "Query-Cond-CTRW-Tuned": lambda: baseline_classical_ctrw(subg, cfg_ctrw, directed=False, normalize_rows=True, rate_scale=best_ctrw[0]),
            "Query-Cond-PPR-Bidir-Tuned": lambda: baseline_query_conditioned_ppr(subg, cfg_bidir, directed=False),
        }
        for name in methods:
            t0 = time.perf_counter()
            scores = solvers[name]()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            records[name]["r1"].append(recall_at_k(scores, positives, k=1, exclude=seeds))
            records[name]["r5"].append(recall_at_k(scores, positives, k=5, exclude=seeds))
            records[name]["r20"].append(recall_at_k(scores, positives, k=20, exclude=seeds))
            records[name]["r50"].append(recall_at_k(scores, positives, k=50, exclude=seeds))
            records[name]["mrr"].append(mrr_score(scores, positives, exclude=seeds))
            records[name]["ndcg5"].append(ndcg_at_k(scores, positives, k=5, exclude=seeds))
            records[name]["ties"].append(rank_tie_rate(scores, cands))
            records[name]["ms"].append(dt_ms)

    summary = {m: {k: float(np.mean(v)) if v else 0.0 for k, v in metrics.items()} for m, metrics in records.items()}
    sig = {}
    if evaluated > 0:
        ref = np.asarray(records["DCQW-Resolvent-GPU"]["mrr"], dtype=np.float64)
        for comp in methods[1:]:
            delta, lo, hi, pval = paired_bootstrap_test(ref, np.asarray(records[comp]["mrr"], dtype=np.float64), seed=42)
            sig[comp] = {"delta_mrr": delta, "ci95": [lo, hi], "p": pval}

    output = {
        "total_queries": len(queries),
        "evaluated_queries": evaluated,
        "dev_tuned_params": {
            "ctrw_rate_scale": best_ctrw[0],
            "ctrw_eta_0": best_ctrw[1],
            "ctrw_dev_mrr": best_ctrw[2],
            "bidir_ppr_eta_0": best_bidir[0],
            "bidir_ppr_dev_mrr": best_bidir[1],
        },
        "summary": summary,
        "significance_mrr": sig,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run dev-tuned CTRW and Bidir PPR controls.")
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--scorer", choices=["lexical", "dense"], default="lexical")
    parser.add_argument("--model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dev-count", type=int, default=200)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out", type=Path, default=Path("results/tuned_ctrw_controls.json"))
    args = parser.parse_args()

    kg = load_tsv_kg(args.triples)
    queries = load_jsonl_queries(args.queries, limit=(None if args.limit <= 0 else args.limit))
    scorer = (
        SentenceTransformerScorer(model_name=args.model, device=args.device)
        if args.scorer == "dense"
        else LexicalTFIDFScorer()
    )
    res = run_tuned_controls(kg, queries, scorer, dev_count=args.dev_count, device=args.device, out_path=args.out)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
