"""Retrieval evaluation metrics, quantum-walk diagnostics, and significance tests."""

from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, Sequence, Set, Tuple

import numpy as np

from dcqw_rag.graph import QuerySubgraph


def rank_nodes(scores: np.ndarray, exclude: Set[int] | None = None) -> np.ndarray:
    """Return node indices sorted descending by score (optionally excluding seed indices)."""
    order = np.argsort(-scores, kind="mergesort")
    if not exclude:
        return order
    return np.array([idx for idx in order if idx not in exclude], dtype=np.int64)


def recall_at_k(scores: np.ndarray, positives: Set[int], k: int, exclude: Set[int] | None = None) -> float:
    if not positives:
        return 0.0
    top_k = set(rank_nodes(scores, exclude=exclude)[:k].tolist())
    return len(top_k & positives) / len(positives)


def precision_at_k(scores: np.ndarray, positives: Set[int], k: int, exclude: Set[int] | None = None) -> float:
    if k <= 0:
        return 0.0
    ranked = rank_nodes(scores, exclude=exclude)[:k]
    if len(ranked) == 0:
        return 0.0
    hits = sum(1 for idx in ranked if idx in positives)
    return hits / len(ranked)


def f1_at_k(scores: np.ndarray, positives: Set[int], k: int, exclude: Set[int] | None = None) -> float:
    p = precision_at_k(scores, positives, k, exclude=exclude)
    r = recall_at_k(scores, positives, k, exclude=exclude)
    return (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0


def mrr_score(scores: np.ndarray, positives: Set[int], exclude: Set[int] | None = None) -> float:
    if not positives:
        return 0.0
    ranked = rank_nodes(scores, exclude=exclude)
    for rank, idx in enumerate(ranked, start=1):
        if int(idx) in positives:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(scores: np.ndarray, positives: Set[int], k: int, exclude: Set[int] | None = None) -> float:
    if not positives:
        return 0.0
    ranked = rank_nodes(scores, exclude=exclude)[:k]
    dcg = sum(1.0 / np.log2(rank + 1) for rank, idx in enumerate(ranked, start=1) if int(idx) in positives)
    ideal_hits = min(len(positives), k)
    idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def rank_tie_rate(scores: np.ndarray, candidate_indices: Sequence[int] | None = None, eps: float = 1e-6) -> float:
    """Fraction of distinct candidate pairs with indistinguishable scores (|s_i - s_j| <= eps)."""
    vals = scores if candidate_indices is None else scores[list(candidate_indices)]
    m = len(vals)
    if m < 2:
        return 0.0
    diffs = np.abs(vals[:, None] - vals[None, :])
    triu_i, triu_j = np.triu_indices(m, k=1)
    ties = np.sum(diffs[triu_i, triu_j] <= eps)
    return float(ties / len(triu_i))


def hub_dominance_mass(scores: np.ndarray, subg: QuerySubgraph, top_frac: float = 0.1) -> float:
    """Total probability mass captured by the top-frac highest-degree nodes in subg."""
    n = subg.num_nodes
    deg = np.zeros(n, dtype=np.int32)
    for e in subg.edges:
        deg[e.u] += 1
        deg[e.v] += 1
    k = max(1, int(np.ceil(top_frac * n)))
    top_hubs = np.argsort(-deg)[:k]
    return float(np.sum(scores[top_hubs]))


def directional_violation_rate(scores: np.ndarray, subg: QuerySubgraph, k: int = 5) -> float:
    """Fraction of top-k non-seed nodes unreachable via forward directed paths from seeds."""
    seeds = set(np.nonzero(subg.seed_vec > 0)[0].tolist())
    adj: Dict[int, list[int]] = {i: [] for i in range(subg.num_nodes)}
    for e in subg.edges:
        adj[e.u].append(e.v)

    reachable: Set[int] = set(seeds)
    q = deque(seeds)
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in reachable:
                reachable.add(v)
                q.append(v)

    ranked = rank_nodes(scores, exclude=seeds)[:k]
    if len(ranked) == 0:
        return 0.0
    violations = sum(1 for idx in ranked if int(idx) not in reachable)
    return violations / len(ranked)


def paired_bootstrap_test(
    metric_a: Sequence[float],
    metric_b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float, float, float]:
    """Paired bootstrap test for (A - B): returns (mean_diff, ci_low, ci_high, two_sided_p)."""
    a = np.asarray(metric_a, dtype=np.float64)
    b = np.asarray(metric_b, dtype=np.float64)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("metric_a and metric_b must have equal non-zero length.")
    diff = a - b
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_low, ci_high = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    # Two-sided p-value around 0 under shifted null
    centered = boot_means - obs
    p_val = float(np.mean(np.abs(centered) >= abs(obs)))
    return obs, ci_low, ci_high, p_val
