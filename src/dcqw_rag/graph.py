"""Directed heterogeneous Knowledge Graph and adaptive query subgraph extraction."""

from __future__ import annotations

from collections import deque
import heapq
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class EdgeRecord:
    """Directed typed edge u --(rel)--> v in a Knowledge Graph."""

    src: int
    dst: int
    rel: str
    weight: float = 1.0


class DirectedKG:
    """In-memory directed multi-relational Knowledge Graph."""

    def __init__(self) -> None:
        self.node_to_idx: Dict[str, int] = {}
        self.idx_to_node: List[str] = []
        self.out_edges: Dict[int, List[EdgeRecord]] = {}
        self.in_edges: Dict[int, List[EdgeRecord]] = {}
        self.edges: List[EdgeRecord] = []

    @property
    def num_nodes(self) -> int:
        return len(self.idx_to_node)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    def add_node(self, node_id: str) -> int:
        if node_id not in self.node_to_idx:
            idx = len(self.idx_to_node)
            self.node_to_idx[node_id] = idx
            self.idx_to_node.append(node_id)
            self.out_edges[idx] = []
            self.in_edges[idx] = []
        return self.node_to_idx[node_id]

    def add_edge(self, src_id: str, rel: str, dst_id: str, weight: float = 1.0) -> None:
        u = self.add_node(src_id)
        v = self.add_node(dst_id)
        rec = EdgeRecord(src=u, dst=v, rel=rel, weight=float(weight))
        self.out_edges[u].append(rec)
        self.in_edges[v].append(rec)
        self.edges.append(rec)

    def add_triples(self, triples: Iterable[Tuple[str, str, str]]) -> None:
        for s, r, o in triples:
            self.add_edge(s, r, o)

    def degree(self, idx: int) -> int:
        return len(self.out_edges.get(idx, ())) + len(self.in_edges.get(idx, ()))


@dataclass
class SubgraphEdge:
    """Local edge within an extracted query-induced subgraph."""

    u: int
    v: int
    rel: str
    weight: float
    fwd_score: float
    bwd_score: float


@dataclass
class QuerySubgraph:
    """Compact query-induced directed subgraph G_q = (V_q, E_q)."""

    node_ids: List[str]
    global_indices: np.ndarray
    seed_vec: np.ndarray
    seed_dist: np.ndarray
    node_align: np.ndarray
    edges: List[SubgraphEdge]

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)


EdgeScorer = Callable[[str, str, str], Tuple[float, float]]
NodeAligner = Callable[[str], float]


def _materialize_subgraph(
    kg: DirectedKG,
    ordered_nodes: List[int],
    dist_map: Dict[int, int],
    seed_scores: Dict[str, float],
    edge_scorer: Optional[EdgeScorer] = None,
    node_aligner: Optional[NodeAligner] = None,
) -> QuerySubgraph:
    """Materialize a QuerySubgraph from an ordered node list and hop distances."""
    global_to_local = {g: i for i, g in enumerate(ordered_nodes)}
    n_q = len(ordered_nodes)
    node_ids = [kg.idx_to_node[g] for g in ordered_nodes]

    seed_vec = np.zeros(n_q, dtype=np.float64)
    for sid, val in seed_scores.items():
        if sid in kg.node_to_idx:
            g = kg.node_to_idx[sid]
            if g in global_to_local and val > 0:
                seed_vec[global_to_local[g]] += float(val)
    seed_vec /= seed_vec.sum()

    seed_dist = np.array([dist_map[g] for g in ordered_nodes], dtype=np.int32)
    if node_aligner is not None:
        node_align = np.clip(np.array([node_aligner(nid) for nid in node_ids], dtype=np.float64), 0.0, 1.0)
    else:
        node_align = np.ones(n_q, dtype=np.float64)

    sub_edges: List[SubgraphEdge] = []
    for g_u in ordered_nodes:
        u_loc = global_to_local[g_u]
        for rec in kg.out_edges[g_u]:
            if rec.dst in global_to_local:
                v_loc = global_to_local[rec.dst]
                if edge_scorer is not None:
                    a_fwd, a_bwd = edge_scorer(kg.idx_to_node[g_u], rec.rel, kg.idx_to_node[rec.dst])
                else:
                    a_fwd, a_bwd = 1.0, 0.0
                sub_edges.append(
                    SubgraphEdge(
                        u=u_loc,
                        v=v_loc,
                        rel=rec.rel,
                        weight=rec.weight,
                        fwd_score=float(a_fwd),
                        bwd_score=float(a_bwd),
                    )
                )

    return QuerySubgraph(
        node_ids=node_ids,
        global_indices=np.array(ordered_nodes, dtype=np.int64),
        seed_vec=seed_vec,
        seed_dist=seed_dist,
        node_align=node_align,
        edges=sub_edges,
    )


def extract_query_subgraph(
    kg: DirectedKG,
    seed_scores: Dict[str, float],
    max_hops: int = 5,
    max_nodes: int = 512,
    include_reverse_in_bfs: bool = False,
    edge_scorer: Optional[EdgeScorer] = None,
    node_aligner: Optional[NodeAligner] = None,
) -> QuerySubgraph:
    """Extract a bounded, hop-annotated directed subgraph G_q around query seeds."""
    if not seed_scores:
        raise ValueError("seed_scores must contain at least one seed entity.")

    dist_map: Dict[int, int] = {}
    queue: deque[int] = deque()
    for sid, val in seed_scores.items():
        if sid in kg.node_to_idx and val > 0:
            gidx = kg.node_to_idx[sid]
            dist_map[gidx] = 0
            queue.append(gidx)

    if not dist_map:
        raise ValueError("No valid seed entities found in Knowledge Graph.")

    ordered_nodes: List[int] = list(dist_map.keys())
    while queue and len(ordered_nodes) < max_nodes:
        u = queue.popleft()
        d = dist_map[u]
        if d >= max_hops:
            continue
        nbrs: List[int] = [e.dst for e in kg.out_edges[u]]
        if include_reverse_in_bfs:
            nbrs.extend(e.src for e in kg.in_edges[u])
        if node_aligner is not None and len(nbrs) > 1:
            nbrs.sort(key=lambda idx: node_aligner(kg.idx_to_node[idx]), reverse=True)
        for v in nbrs:
            if v not in dist_map:
                dist_map[v] = d + 1
                ordered_nodes.append(v)
                queue.append(v)
                if len(ordered_nodes) >= max_nodes:
                    break

    return _materialize_subgraph(kg, ordered_nodes, dist_map, seed_scores, edge_scorer, node_aligner)


def extract_query_subgraph_beam(
    kg: DirectedKG,
    seed_scores: Dict[str, float],
    max_hops: int = 4,
    max_nodes: int = 600,
    include_reverse_in_bfs: bool = True,
    edge_scorer: Optional[EdgeScorer] = None,
    node_aligner: Optional[NodeAligner] = None,
    hop_penalty: float = 0.25,
) -> QuerySubgraph:
    """Query-conditioned best-first beam expansion for scalable subgraph coverage (n_q in {300, 600, 1000})."""
    if not seed_scores:
        raise ValueError("seed_scores must contain at least one seed entity.")

    dist_map: Dict[int, int] = {}
    pq: List[Tuple[float, int, int]] = []
    score_cache: Dict[int, float] = {}

    def _rel_score(gidx: int) -> float:
        if gidx not in score_cache:
            if node_aligner is not None:
                score_cache[gidx] = float(node_aligner(kg.idx_to_node[gidx]))
            else:
                deg = max(1, kg.degree(gidx))
                score_cache[gidx] = 1.0 / np.log1p(deg)
        return score_cache[gidx]

    for sid, val in seed_scores.items():
        if sid in kg.node_to_idx and val > 0:
            gidx = kg.node_to_idx[sid]
            dist_map[gidx] = 0
            heapq.heappush(pq, (0.0, 0, gidx))

    if not dist_map:
        raise ValueError("No valid seed entities found in Knowledge Graph.")

    ordered_nodes: List[int] = []
    expanded: set[int] = set()
    while pq and len(ordered_nodes) < max_nodes:
        _, d, u = heapq.heappop(pq)
        if u in expanded:
            continue
        expanded.add(u)
        ordered_nodes.append(u)
        if d >= max_hops or len(ordered_nodes) >= max_nodes:
            continue

        nbrs: List[int] = [e.dst for e in kg.out_edges[u]]
        if include_reverse_in_bfs:
            nbrs.extend(e.src for e in kg.in_edges[u])
        for v in nbrs:
            nd = d + 1
            if v not in dist_map or nd < dist_map[v]:
                dist_map[v] = nd
                prio = hop_penalty * float(nd) - _rel_score(v)
                heapq.heappush(pq, (prio, nd, v))

    return _materialize_subgraph(kg, ordered_nodes, dist_map, seed_scores, edge_scorer, None)
