"""End-to-end Graph RAG context builder, walk compression, and OpenAI-compatible LLM client."""

from __future__ import annotations

import heapq
import json
import os
import urllib.request
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from dcqw_rag.graph import QuerySubgraph
from dcqw_rag.metrics import rank_nodes


def build_compressed_context(
    subg: QuerySubgraph,
    scores: np.ndarray,
    top_k_nodes: int = 12,
    max_triples: int = 24,
    mode: str = "compressed",
) -> str:
    """Serialize top-ranked DCQW nodes and supporting directed triples into an LLM prompt context.

    Args:
        subg: Extracted QuerySubgraph.
        scores: Stationary node retrieval probabilities pi_inf.
        top_k_nodes: Number of top-ranked entities to retain.
        max_triples: Maximum supporting triples in context.
        mode: 'compressed' (hop-ordered structured paths) or 'raw_triples'.
    """
    ranked_idx = rank_nodes(scores)[:top_k_nodes]
    keep_set = set(ranked_idx.tolist())
    # Include seeds to preserve chain connectivity
    keep_set.update(np.nonzero(subg.seed_vec > 0)[0].tolist())

    triples: List[Tuple[float, int, str]] = []
    for e in subg.edges:
        if e.u in keep_set and e.v in keep_set:
            edge_score = float(scores[e.u] + scores[e.v]) * (0.5 + e.fwd_score)
            hop = int(subg.seed_dist[e.u])
            u_str = subg.node_ids[e.u].replace("_", " ")
            r_str = e.rel.replace("_", " ")
            v_str = subg.node_ids[e.v].replace("_", " ")
            triples.append((edge_score, hop, f"({u_str} --[{r_str}]--> {v_str})"))

    # Deduplicate and sort
    seen = set()
    unique_triples = []
    for sc, hop, text in sorted(triples, key=lambda x: (-x[0], x[1])):
        if text not in seen:
            seen.add(text)
            unique_triples.append((hop, sc, text))
        if len(unique_triples) >= max_triples:
            break

    if mode == "raw_triples":
        return "\n".join(t[2] for t in unique_triples)

    # Hop-ordered compressed reasoning layout
    lines = ["Ranked Entities:"]
    for rank, idx in enumerate(ranked_idx[: min(8, len(ranked_idx))], start=1):
        nid = subg.node_ids[idx].replace("_", " ")
        lines.append(f"{rank}. {nid} (hop={int(subg.seed_dist[idx])}, score={scores[idx]:.4f})")

    lines.append("\nDirected Reasoning Paths:")
    for hop, _, text in sorted(unique_triples, key=lambda x: x[0]):
        lines.append(f"[Hop {hop}] {text}")
    return "\n".join(lines)


def build_path_guided_context(
    subg: QuerySubgraph,
    scores: np.ndarray,
    top_k_nodes: int = 12,
    max_triples: int = 24,
) -> str:
    """Extract highest-mass connected 1-to-4-hop seed-to-target paths preserving bridge entities."""
    n = subg.num_nodes
    ranked_idx = rank_nodes(scores)[:top_k_nodes]
    seeds = set(np.nonzero(subg.seed_vec > 0)[0].tolist())

    # Bidirectional adjacency storing original directed edge record for accurate verbalization
    adj: Dict[int, List[Tuple[int, float, int, str, int]]] = {i: [] for i in range(n)}
    for e in subg.edges:
        edge_rel = max(e.fwd_score, e.bwd_score)
        cost_uv = -float(np.log(max(scores[e.v], 1e-6))) - 0.5 * float(np.log(edge_rel + 0.05))
        cost_vu = -float(np.log(max(scores[e.u], 1e-6))) - 0.5 * float(np.log(edge_rel + 0.05))
        adj[e.u].append((e.v, max(1e-4, cost_uv), e.u, e.rel, e.v))
        adj[e.v].append((e.u, max(1e-4, cost_vu), e.u, e.rel, e.v))

    # Multi-source Dijkstra from all seed entities
    dist = {i: float("inf") for i in range(n)}
    parent: Dict[int, Tuple[int, int, str, int]] = {}
    pq: List[Tuple[float, int]] = []
    for s in seeds:
        dist[s] = 0.0
        heapq.heappush(pq, (0.0, s))

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for nxt, w, orig_u, rel, orig_v in adj[u]:
            nd = d + w
            if nd < dist[nxt]:
                dist[nxt] = nd
                parent[nxt] = (u, orig_u, rel, orig_v)
                heapq.heappush(pq, (nd, nxt))

    # Trace connected paths from seeds to each top-ranked node
    seen_triples = set()
    ordered_triples: List[Tuple[int, float, str]] = []
    for target in ranked_idx:
        if target in seeds or dist[target] == float("inf"):
            continue
        cur = int(target)
        path_edges: List[Tuple[int, str, int]] = []
        hops_guard = 0
        while cur in parent and cur not in seeds and hops_guard < 8:
            prev, orig_u, rel, orig_v = parent[cur]
            path_edges.append((orig_u, rel, orig_v))
            cur = prev
            hops_guard += 1
        path_edges.reverse()
        for h_idx, (ou, rel, ov) in enumerate(path_edges):
            u_str = subg.node_ids[ou].replace("_", " ")
            r_str = rel.replace("_", " ")
            v_str = subg.node_ids[ov].replace("_", " ")
            txt = f"({u_str} --[{r_str}]--> {v_str})"
            if txt not in seen_triples:
                seen_triples.add(txt)
                hop = int(min(subg.seed_dist[ou], subg.seed_dist[ov]))
                edge_mass = float(scores[ou] + scores[ov])
                ordered_triples.append((hop, -edge_mass, txt))
                if len(ordered_triples) >= max_triples:
                    break
        if len(ordered_triples) >= max_triples:
            break

    # Fallback if disconnected or fewer than max_triples
    if not ordered_triples:
        return build_compressed_context(subg, scores, top_k_nodes=top_k_nodes, max_triples=max_triples)

    lines = ["Ranked Entities:"]
    for rank, idx in enumerate(ranked_idx[: min(8, len(ranked_idx))], start=1):
        nid = subg.node_ids[idx].replace("_", " ")
        lines.append(f"{rank}. {nid} (hop={int(subg.seed_dist[idx])}, score={scores[idx]:.4f})")

    lines.append("\nConnected Reasoning Paths:")
    for hop, _, text in sorted(ordered_triples, key=lambda x: (x[0], x[1])):
        lines.append(f"[Hop {hop}] {text}")
    return "\n".join(lines)


def build_flat_cosine_context(
    subg: QuerySubgraph,
    max_triples: int = 24,
) -> str:
    """Construct flat top-ranked triple context ordered purely by triple semantic cosine score."""
    scored: List[Tuple[float, int, str]] = []
    seen = set()
    for e in sorted(subg.edges, key=lambda x: -max(x.fwd_score, x.bwd_score)):
        u_str = subg.node_ids[e.u].replace("_", " ")
        r_str = e.rel.replace("_", " ")
        v_str = subg.node_ids[e.v].replace("_", " ")
        txt = f"({u_str} --[{r_str}]--> {v_str})"
        if txt in seen:
            continue
        seen.add(txt)
        hop = int(min(subg.seed_dist[e.u], subg.seed_dist[e.v]))
        scored.append((max(e.fwd_score, e.bwd_score), hop, txt))
        if len(scored) >= max_triples:
            break

    lines = ["Top Cosine Triples:"]
    for _, hop, txt in scored:
        lines.append(f"[Hop {hop}] {txt}")
    return "\n".join(lines)


def build_oracle_path_context(
    subg: QuerySubgraph,
    positives: Set[int],
    max_triples: int = 24,
) -> str:
    """Construct upper-bound oracle context using shortest paths from seeds to gold nodes."""
    if not positives:
        return build_flat_cosine_context(subg, max_triples=max_triples)
    oracle_scores = np.full(subg.num_nodes, 1e-6, dtype=np.float64)
    for pos in positives:
        if 0 <= pos < subg.num_nodes:
            oracle_scores[pos] = 1.0
    seeds = np.nonzero(subg.seed_vec > 0)[0]
    for s in seeds:
        oracle_scores[s] = max(oracle_scores[s], 0.5)
    return build_path_guided_context(
        subg,
        oracle_scores,
        top_k_nodes=max(12, len(positives) + len(seeds)),
        max_triples=max_triples,
    )


def query_openai_compatible_llm(
    question: str,
    context: str,
    model: str = "meta/llama-3.1-8b-instruct",
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 128,
) -> str:
    """Minimal zero-dependency client for OpenAI / NVIDIA NIM / Azure / vLLM endpoints."""
    url = (base_url or os.environ.get("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")).rstrip("/") + "/chat/completions"
    key = api_key or os.environ.get("LLM_API_KEY", "")
    if not key:
        raise RuntimeError("Set LLM_API_KEY (or pass api_key) to call the LLM endpoint.")

    prompt = (
        "Answer the question concisely using ONLY the provided directed knowledge graph paths.\n\n"
        f"{context}\n\nQuestion: {question}\nAnswer:"
    )
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()
