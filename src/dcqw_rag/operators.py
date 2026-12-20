"""Query-conditioned Hermitian chiral Hamiltonian and GKSL dissipator parameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import scipy.sparse as sp

from dcqw_rag.graph import QuerySubgraph


@dataclass(frozen=True)
class DCQWConfig:
    """Hyperparameters for Dissipative Chiral Quantum Walks (Eq. 3-4)."""

    omega: float = 0.25         # Mixing: 0 = coherent chiral + reset, 1 = classical PPR
    eta_0: float = 0.20         # Baseline seed teleportation reset rate (> 0)
    theta_max: float = np.pi / 2.0  # Max chiral phase magnitude
    kappa: float = 2.5          # Sensitivity of tanh directional phase mapping
    v_pot: float = 1.5          # Spatial-search diagonal potential on query-aligned nodes
    beta: float = 0.35          # Gentle exponential hop-depth reset growth beyond d_0
    mu_hub: float = 0.15        # Semantic-gated hub-degree dissipation rate
    lambda_0: float = 0.25      # Query-gated local dephasing strength beyond d_0
    d_0: int = 1                # Cutoff hop depth before dampening activates
    norm_degree: bool = False   # Optional symmetric degree normalization
    semantic_prior: float = 0.0 # Blend weight for query-aligned prior in |psi_q>
    query_gated: bool = True    # If False, disables semantic gate (blind dampening)

    def __post_init__(self) -> None:
        if not (0.0 <= self.omega <= 1.0):
            raise ValueError(f"omega must be in [0, 1], got {self.omega}")
        if self.eta_0 <= 0.0:
            raise ValueError(f"eta_0 must be strictly positive, got {self.eta_0}")


def _node_total_degrees(subg: QuerySubgraph) -> np.ndarray:
    deg = np.zeros(subg.num_nodes, dtype=np.float64)
    for e in subg.edges:
        deg[e.u] += 1.0
        deg[e.v] += 1.0
    return deg


def build_chiral_hamiltonian(subg: QuerySubgraph, cfg: DCQWConfig) -> sp.csr_matrix:
    """Construct strictly Hermitian Complex Unit Gain Graph Hamiltonian H(q).

    H[v, u] = w_uv * norm * exp(+i * theta_uv), H[u, v] = H[v, u]^*,
    plus spatial-search diagonal potential H[u, u] = v_pot * node_align[u].
    """
    n = subg.num_nodes
    deg = _node_total_degrees(subg) if cfg.norm_degree else np.zeros(n, dtype=np.float64)
    rows, cols, vals = [], [], []
    if cfg.v_pot != 0.0:
        for u in range(n):
            rows.append(u)
            cols.append(u)
            vals.append(complex(cfg.v_pot * float(subg.node_align[u]), 0.0))

    for e in subg.edges:
        if e.u == e.v:
            rows.append(e.u)
            cols.append(e.u)
            vals.append(complex(e.weight, 0.0))
            continue
        theta_uv = cfg.theta_max * np.tanh(cfg.kappa * (e.fwd_score - e.bwd_score))
        deg_scale = (1.0 / np.sqrt((deg[e.u] + 1.0) * (deg[e.v] + 1.0))) if cfg.norm_degree else 1.0
        w_uv = e.weight * deg_scale * (0.10 + 0.90 * max(e.fwd_score, e.bwd_score))
        z_fwd = w_uv * np.exp(1j * theta_uv)
        z_bwd = np.conj(z_fwd)
        rows.extend((e.v, e.u))
        cols.extend((e.u, e.v))
        vals.extend((z_fwd, z_bwd))

    if not vals:
        return sp.csr_matrix((n, n), dtype=np.complex128)
    H = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.complex128)
    # Enforce exact numerical Hermiticity
    return 0.5 * (H + H.getH())


def build_transition_matrix(subg: QuerySubgraph) -> Tuple[sp.csr_matrix, np.ndarray]:
    """Construct row-stochastic directed transition matrix P[u, v] and dangling mask."""
    n = subg.num_nodes
    out_sum = np.zeros(n, dtype=np.float64)
    for e in subg.edges:
        out_sum[e.u] += max(0.0, e.weight)

    dangling = out_sum <= 0.0
    rows, cols, vals = [], [], []
    for e in subg.edges:
        if out_sum[e.u] > 0.0 and e.weight > 0.0:
            rows.append(e.u)
            cols.append(e.v)
            vals.append(e.weight / out_sum[e.u])

    P = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    return P, dangling


def node_damping_rates(subg: QuerySubgraph, cfg: DCQWConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-node seed reset rate eta(u) and local dephasing rate lam(u)."""
    excess = np.maximum(0, subg.seed_dist - cfg.d_0).astype(np.float64)
    gate = (1.0 - subg.node_align) if cfg.query_gated else np.ones_like(subg.node_align)
    deg = _node_total_degrees(subg)
    hub_term = cfg.mu_hub * gate * np.log1p(deg)
    eta_vec = cfg.eta_0 * np.exp(cfg.beta * gate * excess) + hub_term
    dephase_vec = cfg.lambda_0 * gate * excess
    return eta_vec, dephase_vec
