"""Full-split Q1 benchmark runner (Full CWQ, Full WebQSP, MetaQA 3-hop) with GPU resolvent.

Evaluates DCQW-Resolvent (PyTorch GPU/CPU step-propagated exact resolvent) alongside
ablations and classical/quantum/heuristic baselines, reporting R@1, R@5, R@20, R@50,
MRR, NDCG@5, Tie%, ms/q, and paired bootstrap significance tests.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Set

import numpy as np

from dcqw_rag.baselines import (
    baseline_cosine_similarity,
    baseline_pcst_proxy,
    baseline_ppr,
    baseline_query_aware_spreading_activation,
    baseline_query_conditioned_ppr,
    baseline_unitary_ctqw,
)
from dcqw_rag.encoders import LexicalTFIDFScorer, SemanticScorer, SentenceTransformerScorer
from dcqw_rag.graph import DirectedKG, extract_query_subgraph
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


def run_full_suite(
    kg: DirectedKG,
    queries: List[dict],
    scorer: SemanticScorer,
    max_hops: int = 4,
    max_nodes: int = 300,
    device: str | None = None,
    out_path: Path | None = None,
) -> dict:
    """Run full-split Q1 evaluation on a KGQA dataset."""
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
    cfg_no_hub = DCQWConfig(
        omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5,
        beta=0.35, mu_hub=0.0, d_0=1, lambda_0=0.0,
        norm_degree=False, semantic_prior=0.25, query_gated=True,
    )

    methods = [
        "DCQW-Resolvent-GPU",
        "DCQW-NoPhase",
        "DCQW-NoHubDamp",
        "Query-Cond-PPR",
        "Plain-Cosine",
        "Classical-PPR-Dir",
        "Classical-PPR-Sym",
        "Unitary-CTQW",
        "Query-Aware-SA",
        "PCST-Proxy",
    ]
    records: Dict[str, Dict[str, List[float]]] = {
        m: {"r1": [], "r5": [], "r20": [], "r50": [], "mrr": [], "ndcg5": [], "ties": [], "ms": []}
        for m in methods
    }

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
        cands = [i for i in range(subg.num_nodes) if i not in seeds]

        solvers = {
            "DCQW-Resolvent-GPU": lambda: solve_resolvent_torch(subg, cfg_res, device=device),
            "DCQW-NoPhase": lambda: solve_resolvent_torch(subg, cfg_no_phase, device=device),
            "DCQW-NoHubDamp": lambda: solve_resolvent_torch(subg, cfg_no_hub, device=device),
            "Query-Cond-PPR": lambda: baseline_query_conditioned_ppr(subg, cfg_res, directed=True),
            "Plain-Cosine": lambda: baseline_cosine_similarity(subg),
            "Classical-PPR-Dir": lambda: baseline_ppr(subg, alpha=0.18 / 1.18, directed=True),
            "Classical-PPR-Sym": lambda: baseline_ppr(subg, alpha=0.18 / 1.18, directed=False),
            "Unitary-CTQW": lambda: baseline_unitary_ctqw(subg, cfg_res, symmetric=False),
            "Query-Aware-SA": lambda: baseline_query_aware_spreading_activation(subg),
            "PCST-Proxy": lambda: baseline_pcst_proxy(subg),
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

    summary = {
        m: {k: float(np.mean(v)) if v else 0.0 for k, v in metrics.items()}
        for m, metrics in records.items()
    }

    sig = {}
    if evaluated > 0:
        ref = np.asarray(records["DCQW-Resolvent-GPU"]["mrr"], dtype=np.float64)
        for comp in methods[1:]:
            delta, lo, hi, pval = paired_bootstrap_test(
                ref, np.asarray(records[comp]["mrr"], dtype=np.float64), seed=42
            )
            sig[comp] = {"delta_mrr": delta, "ci95": [lo, hi], "p": pval}

    output = {
        "total_queries": len(queries),
        "evaluated_queries": evaluated,
        "summary": summary,
        "significance_mrr": sig,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-split Q1 benchmark suite.")
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--scorer", choices=["lexical", "dense"], default="lexical")
    parser.add_argument("--model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--limit", type=int, default=0, help="0 means full split")
    parser.add_argument("--max-hops", type=int, default=4)
    parser.add_argument("--max-nodes", type=int, default=300)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out", type=Path, default=Path("results/full_q1_suite.json"))
    args = parser.parse_args()

    kg = load_tsv_kg(args.triples)
    queries = load_jsonl_queries(args.queries, limit=(None if args.limit <= 0 else args.limit))
    scorer = (
        SentenceTransformerScorer(model_name=args.model, device=args.device)
        if args.scorer == "dense"
        else LexicalTFIDFScorer()
    )
    res = run_full_suite(kg, queries, scorer, max_hops=args.max_hops, max_nodes=args.max_nodes, device=args.device, out_path=args.out)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
