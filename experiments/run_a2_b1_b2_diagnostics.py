"""Diagnostic runner for Modification Plan items A2, B1, and B2.

A2: Coherent start |psi_q><psi_q| vs incoherent mixed start diag(s_eff).
B1: Distribution of chiral edge phases theta_uv across query subgraphs.
B2: Undirected cycle prevalence and theta gain (DCQW-Resolvent vs DCQW-NoPhase)
    stratified by cyclic vs acyclic subgraphs.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Set

import numpy as np

from dcqw_rag.baselines import baseline_query_conditioned_ppr
from dcqw_rag.encoders import LexicalTFIDFScorer, SemanticScorer, SentenceTransformerScorer
from dcqw_rag.graph import DirectedKG, QuerySubgraph, extract_query_subgraph
from dcqw_rag.metrics import (
    mrr_score,
    ndcg_at_k,
    paired_bootstrap_test,
    recall_at_k,
)
from dcqw_rag.operators import DCQWConfig
from dcqw_rag.solvers import solve_krylov_resolvent, solve_krylov_resolvent_mixed
from experiments.kaggle_runner import load_jsonl_queries, load_tsv_kg


def has_undirected_cycle(subg: QuerySubgraph) -> bool:
    """Return True iff the undirected underlying simple graph of subg has a cycle."""
    n = subg.num_nodes
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seen_edges: Set[tuple[int, int]] = set()
    for e in subg.edges:
        if e.u == e.v:
            continue
        pair = (e.u, e.v) if e.u < e.v else (e.v, e.u)
        if pair in seen_edges:
            continue
        seen_edges.add(pair)
        ru, rv = find(pair[0]), find(pair[1])
        if ru == rv:
            return True
        parent[ru] = rv
    return False


def summarize_thetas(thetas: List[float]) -> Dict[str, float]:
    """Summarize empirical chiral phase distribution (B1)."""
    if not thetas:
        return {"count": 0}
    arr = np.asarray(thetas, dtype=np.float64)
    abs_arr = np.abs(arr)
    return {
        "count": int(arr.size),
        "mean_abs": float(np.mean(abs_arr)),
        "std": float(np.std(arr)),
        "median_abs": float(np.median(abs_arr)),
        "p90_abs": float(np.percentile(abs_arr, 90)),
        "max_abs": float(np.max(abs_arr)),
        "frac_lt_0_05": float(np.mean(abs_arr < 0.05)),
        "frac_lt_0_10": float(np.mean(abs_arr < 0.10)),
        "frac_gt_0_20": float(np.mean(abs_arr > 0.20)),
    }


def run_diagnostics(
    kg: DirectedKG,
    queries: List[dict],
    scorer: SemanticScorer,
    max_hops: int = 4,
    max_nodes: int = 300,
    out_path: Path | None = None,
) -> dict:
    """Run A2, B1, and B2 diagnostics on a KGQA dataset."""
    cfg_res = DCQWConfig(
        omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5,
        beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.0,
        norm_degree=False, semantic_prior=0.25, query_gated=True,
    )
    cfg_no_phase = DCQWConfig(
        omega=0.0, eta_0=0.20, theta_max=0.0, v_pot=1.5,
        beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.0,
        norm_degree=False, semantic_prior=0.25, query_gated=True,
    )

    methods = ["DCQW-Resolvent", "DCQW-MixedStart", "DCQW-NoPhase", "Query-Cond-PPR"]
    records: Dict[str, Dict[str, List[float]]] = {
        m: {"r1": [], "r5": [], "mrr": [], "ndcg5": [], "ms": []} for m in methods
    }
    all_thetas: List[float] = []
    cyclic_flags: List[bool] = []
    evaluated = 0

    for item in queries:
        seeds_map = {s: 1.0 for s in item["seeds"] if s in kg.node_to_idx}
        if not seeds_map:
            continue

        subg = extract_query_subgraph(
            kg, seed_scores=seeds_map, max_hops=max_hops, max_nodes=max_nodes, include_reverse_in_bfs=True
        )
        edge_triples = [(subg.node_ids[e.u], e.rel, subg.node_ids[e.v]) for e in subg.edges]
        node_align_map, edge_score_map = scorer.score_edges_and_nodes(item["question"], subg.node_ids, edge_triples)
        subg.node_align = np.array([node_align_map[nid] for nid in subg.node_ids], dtype=np.float64)
        for e in subg.edges:
            fwd, bwd = edge_score_map[(subg.node_ids[e.u], e.rel, subg.node_ids[e.v])]
            e.fwd_score = fwd
            e.bwd_score = bwd

        id_to_loc = {nid: i for i, nid in enumerate(subg.node_ids)}
        positives: Set[int] = {id_to_loc[a] for a in item["answers"] if a in id_to_loc}
        if not positives:
            continue

        evaluated += 1
        seeds = set(np.nonzero(subg.seed_vec > 0)[0].tolist())
        cyclic_flags.append(has_undirected_cycle(subg))
        for e in subg.edges:
            if e.u != e.v:
                all_thetas.append(float(cfg_res.theta_max * np.tanh(cfg_res.kappa * (e.fwd_score - e.bwd_score))))

        solvers = {
            "DCQW-Resolvent": lambda: solve_krylov_resolvent(subg, cfg_res),
            "DCQW-MixedStart": lambda: solve_krylov_resolvent_mixed(subg, cfg_res),
            "DCQW-NoPhase": lambda: solve_krylov_resolvent(subg, cfg_no_phase),
            "Query-Cond-PPR": lambda: baseline_query_conditioned_ppr(subg, cfg_res, directed=True),
        }
        for name in methods:
            t0 = time.perf_counter()
            pi = solvers[name]()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            records[name]["r1"].append(recall_at_k(pi, positives, k=1, exclude=seeds))
            records[name]["r5"].append(recall_at_k(pi, positives, k=5, exclude=seeds))
            records[name]["mrr"].append(mrr_score(pi, positives, exclude=seeds))
            records[name]["ndcg5"].append(ndcg_at_k(pi, positives, k=5, exclude=seeds))
            records[name]["ms"].append(dt_ms)

    summary = {
        m: {k: float(np.mean(v)) if v else 0.0 for k, v in metrics.items()}
        for m, metrics in records.items()
    }

    sig = {}
    if evaluated > 0:
        ref = np.asarray(records["DCQW-Resolvent"]["mrr"], dtype=np.float64)
        for comp in ["DCQW-MixedStart", "DCQW-NoPhase", "Query-Cond-PPR"]:
            delta, lo, hi, pval = paired_bootstrap_test(
                ref, np.asarray(records[comp]["mrr"], dtype=np.float64), seed=42
            )
            sig[comp] = {"delta_mrr": delta, "ci95": [lo, hi], "p": pval}

    cyc_arr = np.asarray(cyclic_flags, dtype=bool)
    res_mrr = np.asarray(records["DCQW-Resolvent"]["mrr"], dtype=np.float64)
    noph_mrr = np.asarray(records["DCQW-NoPhase"]["mrr"], dtype=np.float64)
    mix_mrr = np.asarray(records["DCQW-MixedStart"]["mrr"], dtype=np.float64)

    def _subset_stats(mask: np.ndarray) -> dict:
        cnt = int(np.sum(mask))
        if cnt == 0:
            return {"count": 0}
        return {
            "count": cnt,
            "res_mrr": float(np.mean(res_mrr[mask])),
            "nophase_mrr": float(np.mean(noph_mrr[mask])),
            "mixed_mrr": float(np.mean(mix_mrr[mask])),
            "theta_delta_mrr": float(np.mean(res_mrr[mask] - noph_mrr[mask])),
            "coherence_delta_mrr": float(np.mean(res_mrr[mask] - mix_mrr[mask])),
        }

    output = {
        "evaluated_queries": evaluated,
        "summary": summary,
        "significance_vs_resolvent": sig,
        "b1_theta_distribution": summarize_thetas(all_thetas),
        "b2_cycle_analysis": {
            "cyclic_fraction": float(np.mean(cyc_arr)) if evaluated > 0 else 0.0,
            "cyclic": _subset_stats(cyc_arr),
            "acyclic": _subset_stats(~cyc_arr),
        },
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run A2/B1/B2 diagnostics.")
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--scorer", choices=["lexical", "dense"], default="lexical")
    parser.add_argument("--model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--max-hops", type=int, default=4)
    parser.add_argument("--max-nodes", type=int, default=300)
    parser.add_argument("--out", type=Path, default=Path("results/a2_b1_b2_diagnostics.json"))
    args = parser.parse_args()

    kg = load_tsv_kg(args.triples)
    queries = load_jsonl_queries(args.queries, limit=args.limit)
    scorer = (
        SentenceTransformerScorer(model_name=args.model, device=None)
        if args.scorer == "dense"
        else LexicalTFIDFScorer()
    )
    res = run_diagnostics(kg, queries, scorer, max_hops=args.max_hops, max_nodes=args.max_nodes, out_path=args.out)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
