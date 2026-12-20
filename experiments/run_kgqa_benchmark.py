"""Directed KGQA benchmark runner (MetaQA / WebQSP / CWQ JSONL format + built-in smoke mode).

Usage:
  python experiments/run_kgqa_benchmark.py --smoke
  python experiments/run_kgqa_benchmark.py --triples path/to/kb.txt --queries path/to/eval.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

from dcqw_rag.baselines import baseline_ppr, baseline_query_aware_spreading_activation, baseline_unitary_ctqw
from dcqw_rag.graph import DirectedKG, extract_query_subgraph
from dcqw_rag.metrics import mrr_score, ndcg_at_k, recall_at_k
from dcqw_rag.operators import DCQWConfig
from dcqw_rag.solvers import solve_krylov_resolvent


def _token_jaccard(a: str, b: str) -> float:
    ta = set(a.lower().replace("_", " ").split())
    tb = set(b.lower().replace("_", " ").split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def load_triples(path: Path) -> DirectedKG:
    kg = DirectedKG()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                kg.add_edge(parts[0], parts[1], parts[2])
    return kg


def build_smoke_kgqa() -> Tuple[DirectedKG, List[dict]]:
    """Create a small multi-relational directed KGQA dataset for offline pipeline verification."""
    kg = DirectedKG()
    triples = [
        ("Inception", "directed_by", "Christopher_Nolan"),
        ("Christopher_Nolan", "born_in", "London"),
        ("London", "capital_of", "United_Kingdom"),
        ("Inception", "stars", "Leonardo_DiCaprio"),
        ("Leonardo_DiCaprio", "acted_in", "Titanic"),
        ("Titanic", "directed_by", "James_Cameron"),
        ("James_Cameron", "born_in", "Kapuskasing"),
        ("Interstellar", "directed_by", "Christopher_Nolan"),
        ("Interstellar", "scored_by", "Hans_Zimmer"),
        ("Hans_Zimmer", "born_in", "Frankfurt"),
        ("Frankfurt", "located_in", "Germany"),
    ]
    kg.add_triples(triples)
    queries = [
        {
            "question": "Which country is the birthplace capital of the director of Inception?",
            "seeds": ["Inception"],
            "answers": ["United_Kingdom"],
        },
        {
            "question": "Where was the composer of Interstellar born and located in?",
            "seeds": ["Interstellar"],
            "answers": ["Germany"],
        },
    ]
    return kg, queries


def evaluate_kgqa(kg: DirectedKG, queries: List[dict], max_hops: int = 4, max_nodes: int = 400) -> None:
    cfg = DCQWConfig(omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, beta=0.7, lambda_0=0.0, query_gated=True)
    metrics: Dict[str, Dict[str, List[float]]] = {
        m: {"r1": [], "r5": [], "mrr": [], "ndcg5": []}
        for m in ("DCQW-Resolvent", "Classical-PPR", "Unitary-CTQW", "Query-Aware-SA")
    }

    for item in queries:
        q_text = item["question"]
        seeds_map = {s: 1.0 for s in item["seeds"] if s in kg.node_to_idx}
        if not seeds_map:
            continue

        def edge_scorer(u: str, rel: str, v: str) -> Tuple[float, float]:
            fwd = 0.3 + 0.7 * _token_jaccard(q_text, f"{u} {rel} {v}")
            bwd = 0.1 + 0.4 * _token_jaccard(q_text, f"{v} {rel} {u}")
            return (fwd, bwd)

        subg = extract_query_subgraph(
            kg,
            seed_scores=seeds_map,
            max_hops=max_hops,
            max_nodes=max_nodes,
            edge_scorer=edge_scorer,
            node_aligner=lambda nid: 0.25 + 0.75 * _token_jaccard(q_text, nid),
        )
        id_to_loc = {nid: i for i, nid in enumerate(subg.node_ids)}
        positives: Set[int] = {id_to_loc[a] for a in item["answers"] if a in id_to_loc}
        if not positives:
            continue
        seeds = set(np.nonzero(subg.seed_vec > 0)[0].tolist())

        runs = {
            "DCQW-Resolvent": solve_krylov_resolvent(subg, cfg),
            "Classical-PPR": baseline_ppr(subg, alpha=0.20 / 1.20, directed=True),
            "Unitary-CTQW": baseline_unitary_ctqw(subg, cfg, symmetric=False),
            "Query-Aware-SA": baseline_query_aware_spreading_activation(subg),
        }
        for name, scores in runs.items():
            metrics[name]["r1"].append(recall_at_k(scores, positives, k=1, exclude=seeds))
            metrics[name]["r5"].append(recall_at_k(scores, positives, k=5, exclude=seeds))
            metrics[name]["mrr"].append(mrr_score(scores, positives, exclude=seeds))
            metrics[name]["ndcg5"].append(ndcg_at_k(scores, positives, k=5, exclude=seeds))

    print("\n=== KGQA Evaluation Summary ===")
    for name, vals in metrics.items():
        if not vals["mrr"]:
            continue
        print(
            f"{name:<18} R@1={np.mean(vals['r1']):.3f}  R@5={np.mean(vals['r5']):.3f}  "
            f"MRR={np.mean(vals['mrr']):.3f}  NDCG@5={np.mean(vals['ndcg5']):.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run built-in multi-relational KGQA smoke test.")
    parser.add_argument("--triples", type=Path, default=None, help="TSV file of (head, rel, tail) triples.")
    parser.add_argument("--queries", type=Path, default=None, help="JSONL file of {question, seeds, answers}.")
    args = parser.parse_args()

    if args.smoke or (args.triples is None or args.queries is None):
        kg, queries = build_smoke_kgqa()
        evaluate_kgqa(kg, queries)
    else:
        kg = load_triples(args.triples)
        with args.queries.open("r", encoding="utf-8") as f:
            queries = [json.loads(line) for line in f if line.strip()]
        evaluate_kgqa(kg, queries)


if __name__ == "__main__":
    main()
