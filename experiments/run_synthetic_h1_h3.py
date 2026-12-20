"""Reproducible H1-H3 multi-query statistical benchmark on directed stress-test KGs.

Tests DCQW-RAG against Classical PPR, Unitary CTQW, Symmetric OQW, Undamped/Blind DCQW,
Query-Aware Spreading Activation, and PCST-Proxy across 60 planted multi-hop queries
with hub traps, directed cycles, and depth-3..5 noisy branches.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

from dcqw_rag.baselines import (
    baseline_blind_damped_dcqw,
    baseline_pcst_proxy,
    baseline_ppr,
    baseline_query_aware_spreading_activation,
    baseline_symmetric_oqw,
    baseline_undamped_dcqw,
    baseline_unitary_ctqw,
)
from dcqw_rag.graph import DirectedKG, QuerySubgraph, extract_query_subgraph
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
from dcqw_rag.solvers import solve_krylov_resolvent, solve_mc_trajectories


def build_planted_multihop_instance(
    rng: np.random.Generator,
    n_nodes: int = 56,
    target_hops: int = 3,
) -> Tuple[QuerySubgraph, Set[int]]:
    """Construct a directed KG query subgraph with:
      - A forward directed multi-hop causal chain (with diamond reinforcement)
      - High-degree bidirectional hub traps
      - Reverse-direction distractors & deep-hop (d >= 3) noisy cross-links
    """
    kg = DirectedKG()
    for i in range(n_nodes):
        kg.add_node(f"e{i}")

    # 1. Forward causal diamond/chain: e0 -> (e1, e2) -> e3 -> ... -> target
    kg.add_edge("e0", "causes", "e1")
    kg.add_edge("e0", "causes", "e2")
    kg.add_edge("e1", "leads_to", "e3")
    kg.add_edge("e2", "leads_to", "e3")
    prev = 3
    next_free = 4
    chain_nodes = {0, 1, 2, 3}
    for _ in range(max(0, target_hops - 2)):
        kg.add_edge(f"e{prev}", "produces", f"e{next_free}")
        chain_nodes.add(next_free)
        prev = next_free
        next_free += 1
    target_node = prev

    # 2. High-degree hub trap (2 hub nodes connected bidirectionally to many leaves)
    hub1, hub2 = next_free, next_free + 1
    next_free += 2
    kg.add_edge("e0", "related_to", f"e{hub1}")
    kg.add_edge(f"e{hub1}", "related_to", "e0")
    kg.add_edge(f"e{hub1}", "related_to", f"e{hub2}")
    kg.add_edge(f"e{hub2}", "related_to", f"e{hub1}")

    # 3. Directed cycle distractor containing reverse-direction neighbors of e0
    cyc_nodes = list(range(next_free, min(n_nodes, next_free + 5)))
    next_free += len(cyc_nodes)
    if len(cyc_nodes) >= 3:
        # Backward edge into e0 to test directional sensitivity
        kg.add_edge(f"e{cyc_nodes[0]}", "causes", "e0")
        for idx in range(len(cyc_nodes) - 1):
            kg.add_edge(f"e{cyc_nodes[idx + 1]}", "causes", f"e{cyc_nodes[idx]}")
        kg.add_edge(f"e{cyc_nodes[0]}", "causes", f"e{cyc_nodes[-1]}")

    # 4. Remaining nodes attached as hub leaves & deep-hop noisy distractors
    remaining = list(range(next_free, n_nodes))
    for i, node_idx in enumerate(remaining):
        hub = hub1 if (i % 2 == 0) else hub2
        kg.add_edge(f"e{hub}", "mentions", f"e{node_idx}")
        kg.add_edge(f"e{node_idx}", "mentions", f"e{hub}")
        if i >= 2 and rng.random() < 0.45:
            prev_n = remaining[int(rng.integers(0, i))]
            kg.add_edge(f"e{prev_n}", "co_occurs", f"e{node_idx}")
        if rng.random() < 0.20:
            c_node = int(rng.choice(list(chain_nodes - {0})))
            kg.add_edge(f"e{c_node}", "co_occurs", f"e{node_idx}")

    def edge_scorer(u_id: str, rel: str, v_id: str) -> Tuple[float, float]:
        u_i, v_i = int(u_id[1:]), int(v_id[1:])
        if u_i in chain_nodes and v_i in chain_nodes and rel in {"causes", "leads_to", "produces"}:
            return (0.92 + float(rng.uniform(-0.04, 0.04)), 0.08)
        if rel == "related_to" or rel == "mentions":
            return (0.28 + float(rng.uniform(-0.05, 0.05)), 0.28)
        return (0.35, 0.15)

    def node_aligner(n_id: str) -> float:
        idx = int(n_id[1:])
        if idx in chain_nodes:
            return float(np.clip(0.88 + rng.uniform(-0.08, 0.08), 0.0, 1.0))
        return float(np.clip(0.18 + rng.uniform(-0.08, 0.12), 0.0, 1.0))

    subg = extract_query_subgraph(
        kg,
        seed_scores={"e0": 1.0},
        max_hops=5,
        max_nodes=n_nodes,
        include_reverse_in_bfs=True,
        edge_scorer=edge_scorer,
        node_aligner=node_aligner,
    )
    id_to_loc = {nid: i for i, nid in enumerate(subg.node_ids)}
    positives = {id_to_loc[f"e{target_node}"]}
    if target_hops >= 3 and "e3" in id_to_loc:
        positives.add(id_to_loc["e3"])
    return subg, positives


def main() -> None:
    rng = np.random.default_rng(42)
    n_queries = 60
    cfg = DCQWConfig(omega=0.22, eta_0=0.18, theta_max=np.pi / 2.0, beta=0.8, lambda_0=0.30, query_gated=True)
    cfg_res = DCQWConfig(omega=0.0, eta_0=0.18, theta_max=np.pi / 2.0, beta=0.8, lambda_0=0.0, query_gated=True)

    methods = [
        "DCQW (MC Hybrid)",
        "DCQW (Krylov Resolvent)",
        "Classical PPR (Dir)",
        "Classical PPR (Sym)",
        "Unitary Chiral CTQW",
        "Symmetric OQW",
        "Undamped DCQW",
        "Blind-Damped DCQW",
        "Query-Aware SA",
        "PCST Proxy",
    ]
    records: Dict[str, Dict[str, List[float]]] = {
        m: {"r5": [], "mrr": [], "ndcg5": [], "ties": [], "hub": [], "dir_viol": [], "ms": []}
        for m in methods
    }

    for q_idx in range(n_queries):
        hops = 3 if q_idx % 2 == 0 else 4
        subg, positives = build_planted_multihop_instance(rng, n_nodes=56, target_hops=hops)
        seeds = set(np.nonzero(subg.seed_vec > 0)[0].tolist())
        cands = [i for i in range(subg.num_nodes) if i not in seeds]

        def _eval(name: str, fn) -> None:
            t0 = time.perf_counter()
            scores = fn()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            records[name]["r5"].append(recall_at_k(scores, positives, k=5, exclude=seeds))
            records[name]["mrr"].append(mrr_score(scores, positives, exclude=seeds))
            records[name]["ndcg5"].append(ndcg_at_k(scores, positives, k=5, exclude=seeds))
            records[name]["ties"].append(rank_tie_rate(scores, cands))
            records[name]["hub"].append(hub_dominance_mass(scores, subg, top_frac=0.1))
            records[name]["dir_viol"].append(directional_violation_rate(scores, subg, k=5))
            records[name]["ms"].append(dt_ms)

        _eval("DCQW (MC Hybrid)", lambda: solve_mc_trajectories(subg, cfg, n_trajectories=160, dt=0.1, seed=42 + q_idx))
        _eval("DCQW (Krylov Resolvent)", lambda: solve_krylov_resolvent(subg, cfg_res))
        _eval("Classical PPR (Dir)", lambda: baseline_ppr(subg, alpha=0.18 / 1.18, directed=True))
        _eval("Classical PPR (Sym)", lambda: baseline_ppr(subg, alpha=0.18 / 1.18, directed=False))
        _eval("Unitary Chiral CTQW", lambda: baseline_unitary_ctqw(subg, cfg, symmetric=False))
        _eval("Symmetric OQW", lambda: baseline_symmetric_oqw(subg, cfg, method="mc"))
        _eval("Undamped DCQW", lambda: baseline_undamped_dcqw(subg, cfg, method="mc"))
        _eval("Blind-Damped DCQW", lambda: baseline_blind_damped_dcqw(subg, cfg, method="mc"))
        _eval("Query-Aware SA", lambda: baseline_query_aware_spreading_activation(subg))
        _eval("PCST Proxy", lambda: baseline_pcst_proxy(subg))

    print(f"\n=== Synthetic H1-H3 Multi-Hop Benchmark (N={n_queries} queries) ===")
    header = f"{'Method':<24} {'R@5':>7} {'MRR':>7} {'NDCG@5':>7} {'Tie%':>7} {'Hub10%':>7} {'DirViol':>8} {'ms/q':>7}"
    print(header)
    print("-" * len(header))
    summary = {}
    for m in methods:
        r = records[m]
        row = {k: float(np.mean(v)) for k, v in r.items()}
        summary[m] = row
        print(
            f"{m:<24} {row['r5']:>7.3f} {row['mrr']:>7.3f} {row['ndcg5']:>7.3f} "
            f"{100*row['ties']:>6.1f}% {100*row['hub']:>6.1f}% {100*row['dir_viol']:>7.1f}% {row['ms']:>7.1f}"
        )

    print("\n=== Paired Bootstrap Significance (DCQW Krylov Resolvent vs. Key Comparators on MRR) ===")
    ref = records["DCQW (Krylov Resolvent)"]["mrr"]
    sig_tests = {}
    for comp in ["Classical PPR (Dir)", "Classical PPR (Sym)", "Unitary Chiral CTQW", "Symmetric OQW", "Undamped DCQW", "PCST Proxy"]:
        diff, lo, hi, p = paired_bootstrap_test(ref, records[comp]["mrr"])
        sig_tests[comp] = {"diff": diff, "ci95": [lo, hi], "p": p}
        print(f"vs {comp:<22}: delta_MRR = {diff:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}], p = {p:.4g}")

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "synthetic_h1_h3_results.json").open("w", encoding="utf-8") as f:
        json.dump({"n_queries": n_queries, "summary": summary, "significance_mrr": sig_tests}, f, indent=2)
    print(f"\nSaved results to {out_dir / 'synthetic_h1_h3_results.json'}")


if __name__ == "__main__":
    main()
