"""Classical, Quantum-Walk, and GraphRAG traversal baselines on QuerySubgraph."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from dcqw_rag.graph import QuerySubgraph, SubgraphEdge
from dcqw_rag.operators import DCQWConfig, build_chiral_hamiltonian, node_damping_rates
from dcqw_rag.solvers import _effective_seed_state, solve_dcqw


def _symmetrize_subgraph(subg: QuerySubgraph) -> QuerySubgraph:
    """Create an undirected/symmetric copy of QuerySubgraph with zero directional phase."""
    seen: Dict[tuple[int, int], float] = {}
    for e in subg.edges:
        a, b = (e.u, e.v) if e.u <= e.v else (e.v, e.u)
        seen[(a, b)] = max(seen.get((a, b), 0.0), e.weight)

    sym_edges = []
    for (a, b), w in seen.items():
        sym_edges.append(SubgraphEdge(u=a, v=b, rel="sym", weight=w, fwd_score=0.5, bwd_score=0.5))
        if a != b:
            sym_edges.append(SubgraphEdge(u=b, v=a, rel="sym", weight=w, fwd_score=0.5, bwd_score=0.5))

    return QuerySubgraph(
        node_ids=subg.node_ids,
        global_indices=subg.global_indices,
        seed_vec=subg.seed_vec,
        seed_dist=subg.seed_dist,
        node_align=subg.node_align,
        edges=sym_edges,
    )


def baseline_ppr(
    subg: QuerySubgraph,
    alpha: float = 0.15,
    directed: bool = True,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> np.ndarray:
    """Classical Personalized PageRank via sparse power iteration."""
    target_subg = subg if directed else _symmetrize_subgraph(subg)
    n = target_subg.num_nodes
    out_sum = np.zeros(n, dtype=np.float64)
    for e in target_subg.edges:
        out_sum[e.u] += max(0.0, e.weight)

    dangling = out_sum <= 0.0
    rows, cols, vals = [], [], []
    for e in target_subg.edges:
        if out_sum[e.u] > 0.0 and e.weight > 0.0:
            rows.append(e.v)
            cols.append(e.u)
            vals.append(e.weight / out_sum[e.u])
    P_T = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)

    pi = target_subg.seed_vec.copy()
    s = target_subg.seed_vec
    for _ in range(max_iter):
        dang_mass = float(np.sum(pi[dangling]))
        pi_next = (1.0 - alpha) * (P_T @ pi + dang_mass * s) + alpha * s
        if np.sum(np.abs(pi_next - pi)) < tol:
            pi = pi_next
            break
        pi = pi_next
    return pi / pi.sum()


def baseline_unitary_ctqw(
    subg: QuerySubgraph,
    cfg: DCQWConfig,
    symmetric: bool = False,
    t_max: float = 15.0,
    num_points: int = 32,
    time_average: bool = True,
) -> np.ndarray:
    """Unitary Continuous-Time Quantum Walk (time-averaged or endpoint)."""
    target_subg = _symmetrize_subgraph(subg) if symmetric else subg
    eff_cfg = replace(cfg, theta_max=0.0) if symmetric else cfg
    H = build_chiral_hamiltonian(target_subg, eff_cfg)
    psi_q = np.sqrt(target_subg.seed_vec).astype(np.complex128)
    states = expm_multiply(-1j * H, psi_q, start=0.0, stop=t_max, num=num_points, endpoint=True)
    probs = np.real(states * np.conj(states))
    if time_average:
        pi = np.mean(probs, axis=0)
    else:
        pi = probs[-1]
    return pi / pi.sum()


def baseline_symmetric_oqw(subg: QuerySubgraph, cfg: DCQWConfig, method: str = "auto") -> np.ndarray:
    """Non-chiral Open Quantum Walk on symmetrized graph (tests H2)."""
    sym_subg = _symmetrize_subgraph(subg)
    sym_cfg = replace(cfg, theta_max=0.0)
    return solve_dcqw(sym_subg, sym_cfg, method=method)


def baseline_undamped_dcqw(subg: QuerySubgraph, cfg: DCQWConfig, method: str = "auto") -> np.ndarray:
    """DCQW without multi-hop or hub dampening (tests H3)."""
    undamped_cfg = replace(cfg, beta=0.0, mu_hub=0.0, lambda_0=0.0)
    return solve_dcqw(subg, undamped_cfg, method=method)


def baseline_blind_damped_dcqw(subg: QuerySubgraph, cfg: DCQWConfig, method: str = "auto") -> np.ndarray:
    """DCQW with unconditioned (non-query-gated) depth dampening."""
    blind_cfg = replace(cfg, query_gated=False)
    return solve_dcqw(subg, blind_cfg, method=method)


def baseline_query_aware_spreading_activation(
    subg: QuerySubgraph,
    decay: float = 0.70,
    max_hops: int = 5,
) -> np.ndarray:
    """Query-aware spreading activation gated by node semantic alignment (cf. Makarov & Glybovets 2026)."""
    n = subg.num_nodes
    act = subg.seed_vec.copy()
    accum = act.copy()
    for _ in range(max_hops):
        nxt = np.zeros(n, dtype=np.float64)
        for e in subg.edges:
            if act[e.u] > 0.0:
                gate = 0.2 + 0.8 * subg.node_align[e.v]
                nxt[e.v] += act[e.u] * decay * e.fwd_score * gate
        s = nxt.sum()
        if s <= 1e-12:
            break
        nxt /= s
        accum += nxt
        act = nxt
    return accum / accum.sum()


def baseline_pcst_proxy(subg: QuerySubgraph, edge_cost: float = 0.25) -> np.ndarray:
    """Greedy rooted Prize-Collecting Steiner Tree proxy scorer (cf. G-Retriever / DAGR)."""
    n = subg.num_nodes
    prizes = subg.node_align.copy()
    scores = subg.seed_vec.copy() + 0.5 * prizes * (subg.seed_dist == 0)
    visited = set(np.nonzero(subg.seed_vec > 0)[0].tolist())

    frontier = [e for e in subg.edges if e.u in visited and e.v not in visited]
    while frontier:
        best_edge = max(frontier, key=lambda e: prizes[e.v] * e.fwd_score - edge_cost)
        net_gain = prizes[best_edge.v] * best_edge.fwd_score - edge_cost
        if net_gain <= 0:
            break
        visited.add(best_edge.v)
        scores[best_edge.v] = max(scores[best_edge.v], net_gain + 0.2 * scores[best_edge.u])
        frontier = [e for e in frontier if e.v not in visited]
        frontier.extend(e for e in subg.edges if e.u == best_edge.v and e.v not in visited)

    s = scores.sum()
    return scores / s if s > 0 else subg.seed_vec.copy()


def baseline_cosine_similarity(subg: QuerySubgraph) -> np.ndarray:
    """Plain dense/lexical node cosine similarity baseline (Audit Must-Have #1)."""
    scores = np.maximum(0.0, subg.node_align.copy()) + 1e-9 * subg.seed_vec
    s = scores.sum()
    return scores / s if s > 0 else subg.seed_vec.copy()


def baseline_query_conditioned_ppr(
    subg: QuerySubgraph,
    cfg: DCQWConfig,
    directed: bool = True,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> np.ndarray:
    """Exact classical omega=1 limit of DCQW with identical semantic_prior, edge weights, and hub/hop damping."""
    _, P_T, dangling, s_eff, alpha_u = _build_query_cond_ppr_components(subg, cfg, directed)
    pi = s_eff.copy()
    for _ in range(max_iter):
        dang_mass = float(np.sum((1.0 - alpha_u[dangling]) * pi[dangling]))
        flow = P_T @ ((1.0 - alpha_u) * pi)
        reset_mass = float(np.sum(alpha_u * pi))
        pi_next = flow + (dang_mass + reset_mass) * s_eff
        if np.sum(np.abs(pi_next - pi)) < tol:
            pi = pi_next
            break
        pi = pi_next
    return pi / pi.sum()


def baseline_classical_ctrw(
    subg: QuerySubgraph,
    cfg: DCQWConfig,
    directed: bool = False,
    normalize_rows: bool = True,
    rate_scale: float = 1.0,
) -> np.ndarray:
    """Classical Continuous-Time Random Walk (CTRW) with identical features, potential bias, and reset.

    When normalize_rows=True, each non-dangling node has unit base jump rate scaled by rate_scale:
    Q = rate_scale * (P_pot^T - I), solving (diag(eta) - Q) pi = s_eff via sparse linear solve.
    """
    from scipy.sparse.linalg import spsolve

    target_subg = subg if directed else _symmetrize_subgraph(subg)
    n = target_subg.num_nodes
    edge_pairs: List[tuple[int, int, float]] = []
    out_sum = np.zeros(n, dtype=np.float64)

    for e in target_subg.edges:
        if e.u == e.v:
            continue
        w_uv = max(0.0, e.weight * (0.05 + 0.95 * max(e.fwd_score, e.bwd_score)))
        pot_bias = 1.0 + max(0.0, cfg.v_pot) * float(target_subg.node_align[e.v])
        rate = w_uv * pot_bias
        if rate > 0.0:
            edge_pairs.append((e.v, e.u, rate))
            out_sum[e.u] += rate

    rows, cols, vals = [], [], []
    eff_out = np.zeros(n, dtype=np.float64)
    for v, u, rate in edge_pairs:
        scaled = rate_scale * (rate / out_sum[u] if (normalize_rows and out_sum[u] > 0.0) else rate)
        rows.append(v)
        cols.append(u)
        vals.append(scaled)
        eff_out[u] += scaled

    eta_vec, _ = node_damping_rates(target_subg, cfg)
    for u in range(n):
        rows.append(u)
        cols.append(u)
        vals.append(-(eff_out[u] + eta_vec[u]))

    # Solve (diag(eta) - Q) pi = s_eff  <=>  (-M) pi = s_eff
    M_neg = sp.csr_matrix(([-v for v in vals], (rows, cols)), shape=(n, n), dtype=np.float64)
    psi_q = _effective_seed_state(target_subg, cfg)
    s_eff = np.real(psi_q * np.conj(psi_q))
    s_eff /= s_eff.sum()

    pi = np.asarray(spsolve(M_neg, s_eff), dtype=np.float64)
    pi = np.maximum(0.0, pi)
    s = float(pi.sum())
    return pi / s if s > 0 else target_subg.seed_vec.copy()


def _build_query_cond_ppr_components(subg: QuerySubgraph, cfg: DCQWConfig, directed: bool):
    """Build transition matrix P_T, dangling mask, s_eff, and alpha_u for Query-Cond-PPR."""
    target_subg = subg if directed else _symmetrize_subgraph(subg)
    n = target_subg.num_nodes
    out_sum = np.zeros(n, dtype=np.float64)
    edge_w = []
    for e in target_subg.edges:
        w_uv = max(0.0, e.weight * (0.05 + 0.95 * max(e.fwd_score, e.bwd_score)))
        edge_w.append(w_uv)
        out_sum[e.u] += w_uv

    dangling = out_sum <= 0.0
    rows, cols, vals = [], [], []
    for e, w_uv in zip(target_subg.edges, edge_w):
        if out_sum[e.u] > 0.0 and w_uv > 0.0:
            rows.append(e.v)
            cols.append(e.u)
            vals.append(w_uv / out_sum[e.u])
    P_T = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    psi_q = _effective_seed_state(target_subg, cfg)
    s_eff = np.real(psi_q * np.conj(psi_q))
    s_eff /= s_eff.sum()
    eta_vec, _ = node_damping_rates(target_subg, cfg)
    alpha_u = eta_vec / (1.0 + eta_vec)
    return target_subg, P_T, dangling, s_eff, alpha_u


def baseline_query_conditioned_ppr_gpu(
    subg: QuerySubgraph,
    cfg: DCQWConfig,
    directed: bool = False,
    device: str = "cuda",
    max_iter: int = 200,
    tol: float = 1e-10,
) -> np.ndarray:
    """PyTorch CUDA/CPU sparse-matrix implementation of Query-Cond-PPR for hardware latency parity."""
    import torch

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    target_subg, P_T, dangling, s_eff, alpha_u = _build_query_cond_ppr_components(subg, cfg, directed)
    n = target_subg.num_nodes
    P_T_t = torch.sparse_csr_tensor(
        torch.as_tensor(P_T.indptr, dtype=torch.int64, device=dev),
        torch.as_tensor(P_T.indices, dtype=torch.int64, device=dev),
        torch.as_tensor(P_T.data, dtype=torch.float64, device=dev),
        size=(n, n),
        device=dev,
    )
    s_t = torch.as_tensor(s_eff, dtype=torch.float64, device=dev)
    alpha_t = torch.as_tensor(alpha_u, dtype=torch.float64, device=dev)
    one_minus_alpha = 1.0 - alpha_t
    dang_t = torch.as_tensor(dangling, dtype=torch.bool, device=dev)

    pi = s_t.clone()
    for _ in range(max_iter):
        dang_mass = torch.sum(one_minus_alpha[dang_t] * pi[dang_t]) if torch.any(dang_t) else pi.new_tensor(0.0)
        flow = torch.mv(P_T_t, one_minus_alpha * pi)
        reset_mass = torch.sum(alpha_t * pi)
        pi_next = flow + (dang_mass + reset_mass) * s_t
        if float(torch.sum(torch.abs(pi_next - pi)).item()) < tol:
            pi = pi_next
            break
        pi = pi_next
    pi_np = torch.clamp(pi, min=0.0).detach().cpu().numpy()
    s = float(pi_np.sum())
    return pi_np / s if s > 0 else target_subg.seed_vec.copy()


def baseline_qafd_rag(
    subg: QuerySubgraph,
    cfg: DCQWConfig,
    max_iter: int = 50,
    step_size: float = 0.25,
) -> np.ndarray:
    """Query-Aware Flow Diffusion (QAFD-RAG, ICLR 2026) adapted to QuerySubgraph."""
    sym_subg = _symmetrize_subgraph(subg)
    n = sym_subg.num_nodes
    out_sum = np.zeros(n, dtype=np.float64)
    edge_w = []
    for e in sym_subg.edges:
        w_uv = max(0.0, e.weight * (0.10 + 0.90 * 0.5 * (e.fwd_score + e.bwd_score)))
        edge_w.append(w_uv)
        out_sum[e.u] += w_uv

    rows, cols, vals = [], [], []
    for e, w_uv in zip(sym_subg.edges, edge_w):
        if out_sum[e.u] > 0.0 and w_uv > 0.0:
            rows.append(e.v)
            cols.append(e.u)
            vals.append(w_uv / out_sum[e.u])
    P_T = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)

    psi_q = _effective_seed_state(sym_subg, cfg)
    s_eff = np.real(psi_q * np.conj(psi_q))
    s_eff /= s_eff.sum()

    # Semantic sink capacities prioritize high-alignment nodes during flow diffusion
    sink_cap = (0.05 + 0.95 * sym_subg.node_align) * (1.0 / float(max(1, n))) * float(n) * 0.15
    mass = s_eff.copy() * float(n) * 0.15
    routed = np.zeros(n, dtype=np.float64)
    for _ in range(max_iter):
        excess = np.maximum(0.0, mass - sink_cap)
        if float(excess.sum()) <= 1e-10:
            break
        routed += np.minimum(mass, sink_cap) * 0.1
        pushed = step_size * excess
        mass = mass - pushed + P_T @ pushed
    total = routed + np.maximum(0.0, mass)
    total *= 0.5 + 0.5 * sym_subg.node_align
    s = float(total.sum())
    return total / s if s > 0 else sym_subg.seed_vec.copy()


def _greedy_rooted_pcst_scores(
    subg: QuerySubgraph,
    prizes: np.ndarray,
    edge_cost: float = 0.25,
    tie_scores: Optional[np.ndarray] = None,
    tie_eps: float = 0.0,
    shift_visited: bool = False,
) -> np.ndarray:
    """Shared greedy rooted PCST scorer preserving exact baseline_pcst_proxy equivalence when unshifted."""
    scores = subg.seed_vec.copy() + 0.5 * prizes * (subg.seed_dist == 0)
    visited = set(np.nonzero(subg.seed_vec > 0)[0].tolist())

    frontier = [e for e in subg.edges if e.u in visited and e.v not in visited]
    while frontier:
        best_edge = max(frontier, key=lambda e: prizes[e.v] * e.fwd_score - edge_cost)
        net_gain = prizes[best_edge.v] * best_edge.fwd_score - edge_cost
        if net_gain <= 0:
            break
        visited.add(best_edge.v)
        scores[best_edge.v] = max(scores[best_edge.v], net_gain + 0.2 * scores[best_edge.u])
        frontier = [e for e in frontier if e.v not in visited]
        frontier.extend(e for e in subg.edges if e.u == best_edge.v and e.v not in visited)

    if shift_visited and visited:
        for u in visited:
            scores[u] += 1.0
    if tie_scores is not None and tie_eps > 0.0:
        n = subg.num_nodes
        t_arr = np.asarray(tie_scores, dtype=np.float64)
        t_max = float(np.max(t_arr))
        t_norm = t_arr / t_max if t_max > 0.0 else t_arr
        for u in range(n):
            if u not in visited:
                scores[u] = max(scores[u], tie_eps * max(0.0, float(t_norm[u])))

    s = float(scores.sum())
    return scores / s if s > 0 else subg.seed_vec.copy()


def baseline_pcst_cosine_tiebreak(
    subg: QuerySubgraph,
    edge_cost: float = 0.25,
    tie_eps: float = 1e-2,
) -> np.ndarray:
    """PCST-Proxy with continuous cosine tie-breaking outside the pruned tree."""
    return _greedy_rooted_pcst_scores(
        subg,
        prizes=subg.node_align.copy(),
        edge_cost=edge_cost,
        tie_scores=subg.node_align,
        tie_eps=tie_eps,
        shift_visited=True,
    )


def baseline_pcst_fast(
    subg: QuerySubgraph,
    edge_cost: float = 0.25,
    prizes: Optional[np.ndarray] = None,
    tie_scores: Optional[np.ndarray] = None,
    tie_eps: float = 1e-2,
) -> np.ndarray:
    """Exact/Goemans-Williamson Steiner Tree via `pcst_fast` (used by G-Retriever)."""
    try:
        import pcst_fast
    except ImportError as exc:
        raise ImportError(
            "`pcst_fast` is required for baseline_pcst_fast. Install via `pip install pcst_fast`."
        ) from exc

    n = subg.num_nodes
    p_arr = np.maximum(0.0, subg.node_align.copy() if prizes is None else np.asarray(prizes, dtype=np.float64))
    best_edge: Dict[tuple[int, int], float] = {}
    for e in subg.edges:
        if e.u == e.v:
            continue
        a, b = (e.u, e.v) if e.u < e.v else (e.v, e.u)
        rel_w = max(e.fwd_score, e.bwd_score)
        cost = max(1e-4, edge_cost * (1.25 - rel_w))
        if (a, b) not in best_edge or cost < best_edge[(a, b)]:
            best_edge[(a, b)] = cost

    if not best_edge:
        return baseline_pcst_cosine_tiebreak(subg, edge_cost=edge_cost, tie_eps=tie_eps)

    edges_np = np.array(list(best_edge.keys()), dtype=np.int64)
    costs_np = np.array(list(best_edge.values()), dtype=np.float64)
    root = int(np.argmax(subg.seed_vec)) if np.any(subg.seed_vec > 0) else 0
    # Boost root prize so the rooted tree keeps query seed anchors
    p_arr[root] = max(p_arr[root], float(np.max(p_arr)) + edge_cost)

    sel_nodes, sel_edges = pcst_fast.pcst_fast(edges_np, p_arr, costs_np, root, 1, "gw", 0)
    visited = set(int(u) for u in sel_nodes)
    scores = subg.seed_vec.copy()
    max_incident = np.zeros(n, dtype=np.float64)
    for e_idx in sel_edges:
        u, v = int(edges_np[e_idx, 0]), int(edges_np[e_idx, 1])
        w = max(0.0, edge_cost * 1.25 - float(costs_np[e_idx]))
        max_incident[u] = max(max_incident[u], w)
        max_incident[v] = max(max_incident[v], w)
    for u in visited:
        scores[u] = max(scores[u], 1.0 + float(p_arr[u]) + 0.1 * float(max_incident[u]))

    if tie_scores is not None and tie_eps > 0.0:
        t_arr = np.asarray(tie_scores, dtype=np.float64)
        t_max = float(np.max(t_arr))
        t_norm = t_arr / t_max if t_max > 0.0 else t_arr
        for u in range(n):
            if u not in visited:
                scores[u] = max(scores[u], tie_eps * max(0.0, float(t_norm[u])))

    s = float(scores.sum())
    return scores / s if s > 0 else subg.seed_vec.copy()


def baseline_walk_prized_pcst(
    subg: QuerySubgraph,
    walk_scores: np.ndarray,
    lam: float = 0.5,
    edge_cost: float = 0.25,
    use_pcst_fast: bool = False,
    tie_eps: float = 1e-2,
    gate_tiebreak_by_lam: bool = True,
) -> np.ndarray:
    """Walk-guided Steiner tree scorer blending local node alignment and global walk mass.

    Covers `DCQW-Prized-PCST`, `CTRW-Prized-PCST`, and `PPR-Bidir-Prized-PCST`.
    When `use_pcst_fast=False` and `gate_tiebreak_by_lam=True`, setting `lam == 0.0`
    reproduces `baseline_pcst_proxy` identically.
    """
    w_arr = np.maximum(0.0, np.asarray(walk_scores, dtype=np.float64))
    w_max = float(np.max(w_arr))
    w_norm = w_arr / w_max if w_max > 0.0 else w_arr
    prizes = (1.0 - float(lam)) * subg.node_align + float(lam) * w_norm

    if use_pcst_fast:
        eff_tie = w_norm if (not gate_tiebreak_by_lam or lam > 0.0) else None
        return baseline_pcst_fast(subg, edge_cost=edge_cost, prizes=prizes, tie_scores=eff_tie, tie_eps=tie_eps)

    if gate_tiebreak_by_lam and lam == 0.0:
        return _greedy_rooted_pcst_scores(
            subg, prizes=prizes, edge_cost=edge_cost, tie_scores=None, tie_eps=0.0, shift_visited=False
        )
    return _greedy_rooted_pcst_scores(
        subg, prizes=prizes, edge_cost=edge_cost, tie_scores=w_norm, tie_eps=tie_eps, shift_visited=True
    )


def baseline_dcqw_no_reset(
    subg: QuerySubgraph,
    cfg: DCQWConfig,
    horizon: float = 12.0,
    num_steps: int = 75,
    device: Optional[str] = None,
) -> np.ndarray:
    """Ablation: continuous-time propagation with negligible seed reset (eta_0=1e-4, finite T)."""
    import torch

    dev = torch.device(device if (device is not None and (device != "cuda" or torch.cuda.is_available())) else ("cuda" if torch.cuda.is_available() else "cpu"))
    no_reset_cfg = replace(cfg, eta_0=1e-4)
    H = (1.0 - no_reset_cfg.omega) * build_chiral_hamiltonian(subg, no_reset_cfg)
    eta_vec, _ = node_damping_rates(subg, no_reset_cfg)
    excess_eta = np.maximum(0.0, eta_vec - no_reset_cfg.eta_0)
    A_gen = -1j * H - 0.5 * sp.diags(excess_eta, format="csr", dtype=np.complex128)
    dt = horizon / float(num_steps)
    psi = torch.as_tensor(_effective_seed_state(subg, no_reset_cfg), dtype=torch.complex128, device=dev)
    U_dt = torch.linalg.matrix_exp(torch.as_tensor(A_gen.toarray(), dtype=torch.complex128, device=dev) * dt)

    pi = torch.zeros(subg.num_nodes, dtype=torch.float64, device=dev)
    for k in range(num_steps + 1):
        w = 0.5 if (k == 0 or k == num_steps) else 1.0
        pi += w * (psi.real * psi.real + psi.imag * psi.imag)
        if k < num_steps:
            psi = U_dt @ psi
    pi_np = torch.clamp(pi, min=0.0).detach().cpu().numpy()
    s = float(pi_np.sum())
    return pi_np / s if s > 0 else subg.seed_vec.copy()


def baseline_hipporag2_ppr(
    subg: QuerySubgraph,
    cfg: DCQWConfig,
    prune_quantile: float = 0.25,
) -> np.ndarray:
    """HippoRAG 2-style recognition-memory PPR on pruned query subgraph."""
    n = subg.num_nodes
    seeds = set(np.nonzero(subg.seed_vec > 0)[0].tolist())
    if n <= 4 or prune_quantile <= 0.0:
        return baseline_query_conditioned_ppr(subg, cfg, directed=False)

    non_seed_align = [float(subg.node_align[i]) for i in range(n) if i not in seeds]
    if not non_seed_align:
        return baseline_query_conditioned_ppr(subg, cfg, directed=False)
    thresh = float(np.quantile(non_seed_align, prune_quantile))
    keep = {i for i in range(n) if (i in seeds or subg.node_align[i] >= thresh)}
    filtered_edges = [e for e in subg.edges if e.u in keep and e.v in keep]
    pruned_subg = QuerySubgraph(
        node_ids=subg.node_ids,
        global_indices=subg.global_indices,
        seed_vec=subg.seed_vec,
        seed_dist=subg.seed_dist,
        node_align=np.where(np.isin(np.arange(n), list(keep)), subg.node_align, 0.0),
        edges=filtered_edges,
    )
    return baseline_query_conditioned_ppr(pruned_subg, cfg, directed=False)
