"""Exact, Sparse Krylov Resolvent, and Monte Carlo Trajectory GKSL solvers."""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from dcqw_rag.graph import QuerySubgraph
from dcqw_rag.operators import (
    DCQWConfig,
    build_chiral_hamiltonian,
    build_transition_matrix,
    node_damping_rates,
)


def solve_exact_liouvillian(
    subg: QuerySubgraph,
    cfg: DCQWConfig,
    return_density: bool = False,
    max_exact_nodes: int = 64,
) -> np.ndarray:
    """Exact dense GKSL steady-state solver (O(n^2) memory, O(n^6) solve).

    Intended for small motifs and unit-test verification of scalable solvers.
    """
    n = subg.num_nodes
    if n > max_exact_nodes:
        raise ValueError(
            f"Exact dense Liouvillian exceeds max_exact_nodes={max_exact_nodes} (got n={n}). "
            "Use solve_krylov_resolvent or solve_mc_trajectories."
        )

    H = build_chiral_hamiltonian(subg, cfg).toarray()
    P, dangling = build_transition_matrix(subg)
    P_dense = P.toarray()
    eta_vec, dephase_vec = node_damping_rates(subg, cfg)
    psi_q = _effective_seed_state(subg, cfg)

    I = np.eye(n, dtype=np.complex128)
    H_eff = (1.0 - cfg.omega) * H
    L = -1j * (np.kron(I, H_eff) - np.kron(H_eff.T, I))

    def _add_jump(J: np.ndarray) -> None:
        nonlocal L
        JdJ = J.conj().T @ J
        L += np.kron(J.conj(), J) - 0.5 * (np.kron(I, JdJ) + np.kron(JdJ.T, I))

    # 1. Directed open-system edge jumps (with dangling teleportation)
    if cfg.omega > 0.0:
        for u in range(n):
            if not dangling[u]:
                nz = np.nonzero(P_dense[u])[0]
                for v in nz:
                    J = np.zeros((n, n), dtype=np.complex128)
                    J[v, u] = np.sqrt(cfg.omega * P_dense[u, v])
                    _add_jump(J)
            else:
                for v in np.nonzero(subg.seed_vec > 0)[0]:
                    J = np.zeros((n, n), dtype=np.complex128)
                    J[v, u] = np.sqrt(cfg.omega * subg.seed_vec[v])
                    _add_jump(J)

    # 2. Seed teleportation reset (baseline + depth-gated)
    for u in range(n):
        Jr = np.zeros((n, n), dtype=np.complex128)
        Jr[:, u] = np.sqrt(eta_vec[u]) * psi_q
        _add_jump(Jr)

    # 3. Query-gated local dephasing
    for u in range(n):
        if dephase_vec[u] > 0.0:
            Jd = np.zeros((n, n), dtype=np.complex128)
            Jd[u, u] = np.sqrt(dephase_vec[u])
            _add_jump(Jd)

    # Solve L vec(rho) = 0 subject to Tr(rho) = 1
    A = L.copy()
    tr_row = np.eye(n, dtype=np.complex128).reshape(1, n * n, order="F")
    A[0, :] = tr_row[0, :]
    b = np.zeros(n * n, dtype=np.complex128)
    b[0] = 1.0
    vec_rho = np.linalg.solve(A, b)
    rho = vec_rho.reshape((n, n), order="F")
    rho = 0.5 * (rho + rho.conj().T)
    rho /= np.trace(rho).real

    if return_density:
        return rho
    pi = np.maximum(0.0, np.real(np.diag(rho)))
    return pi / pi.sum()


def _effective_seed_probs(subg: QuerySubgraph, cfg: DCQWConfig) -> np.ndarray:
    """Build normalized effective seed distribution s_eff with optional semantic prior."""
    s = subg.seed_vec.copy()
    if cfg.semantic_prior > 0.0:
        logits = 4.0 * subg.node_align
        logits -= np.max(logits)
        sem_p = np.exp(logits)
        sem_p /= sem_p.sum()
        s = (1.0 - cfg.semantic_prior) * s + cfg.semantic_prior * sem_p
        s /= s.sum()
    return s


def _effective_seed_state(subg: QuerySubgraph, cfg: DCQWConfig) -> np.ndarray:
    """Build pure reset/initial state |psi_q> = sqrt(s_eff)."""
    return np.sqrt(_effective_seed_probs(subg, cfg)).astype(np.complex128)


def _build_resolvent_quadrature(
    subg: QuerySubgraph,
    cfg: DCQWConfig,
    num_quad_points: Optional[int] = None,
    tail_eps: float = 1e-3,
    max_excess_eta: Optional[float] = None,
):
    """Build non-Hermitian generator and trapezoidal quadrature weights for the resolvent."""
    H = (1.0 - cfg.omega) * build_chiral_hamiltonian(subg, cfg)
    eta_vec, _ = node_damping_rates(subg, cfg)
    excess_eta = np.maximum(0.0, eta_vec - cfg.eta_0)
    if max_excess_eta is not None:
        excess_eta = np.minimum(excess_eta, float(max_excess_eta))
    if np.any(excess_eta > 0):
        A_gen = -1j * H - 0.5 * sp.diags(excess_eta, format="csr", dtype=np.complex128)
    else:
        A_gen = -1j * H

    t_max = max(12.0, -np.log(tail_eps) / cfg.eta_0)
    if num_quad_points is None:
        num_quad_points = max(96, int(np.ceil(t_max / 0.16)))
    dt = t_max / num_quad_points
    t_grid = np.linspace(0.0, t_max, num_quad_points + 1)
    quad_w = np.ones(num_quad_points + 1, dtype=np.float64) * dt
    quad_w[0] *= 0.5
    quad_w[-1] *= 0.5
    exp_w = cfg.eta_0 * np.exp(-cfg.eta_0 * t_grid) * quad_w
    return A_gen, exp_w, t_max, num_quad_points


def solve_krylov_resolvent(
    subg: QuerySubgraph,
    cfg: DCQWConfig,
    num_quad_points: Optional[int] = None,
    tail_eps: float = 1e-3,
    max_excess_eta: Optional[float] = None,
) -> np.ndarray:
    """Scalable O(n_q)-memory, O(K * nnz_q)-time Quantum Resolvent solver (Theorem 1 & Prop. 4).

    Exact for omega=0, lambda_0=0 and arbitrary node-dependent reset Gamma_u = eta_0 + Delta_eta(u) > 0
    via normalized no-jump renewal quadrature.
    """
    A_gen, exp_w, t_max, nq = _build_resolvent_quadrature(
        subg, cfg, num_quad_points, tail_eps, max_excess_eta=max_excess_eta
    )
    psi_q = _effective_seed_state(subg, cfg)
    states = expm_multiply(A_gen, psi_q, start=0.0, stop=t_max, num=nq + 1, endpoint=True)
    probs_t = np.real(states * np.conj(states))
    pi = np.sum(exp_w[:, None] * probs_t, axis=0)
    pi = np.maximum(0.0, pi)
    s = pi.sum()
    return pi / s if s > 0 else subg.seed_vec.copy()


def solve_krylov_resolvent_mixed(
    subg: QuerySubgraph,
    cfg: DCQWConfig,
    num_quad_points: Optional[int] = None,
    tail_eps: float = 1e-3,
) -> np.ndarray:
    """Quantum Resolvent with incoherent mixed start state rho_0 = diag(s_eff) (A2 control)."""
    n = subg.num_nodes
    A_gen, exp_w, t_max, nq = _build_resolvent_quadrature(subg, cfg, num_quad_points, tail_eps)
    s_eff = _effective_seed_probs(subg, cfg)
    nz = np.nonzero(s_eff > 1e-12)[0]
    if len(nz) == 0:
        return subg.seed_vec.copy()

    basis = np.zeros((n, len(nz)), dtype=np.complex128)
    basis[nz, np.arange(len(nz))] = 1.0
    states = expm_multiply(A_gen, basis, start=0.0, stop=t_max, num=nq + 1, endpoint=True)
    probs_t = np.real(states * np.conj(states))
    probs_mixed_t = probs_t @ s_eff[nz]
    pi = np.sum(exp_w[:, None] * probs_mixed_t, axis=0)
    pi = np.maximum(0.0, pi)
    s = pi.sum()
    return pi / s if s > 0 else subg.seed_vec.copy()


def solve_resolvent_torch(
    subg: QuerySubgraph,
    cfg: DCQWConfig,
    num_quad_points: Optional[int] = None,
    tail_eps: float = 1e-3,
    device: Optional[str] = None,
    max_excess_eta: Optional[float] = None,
) -> np.ndarray:
    """GPU/PyTorch-accelerated exact Quantum Resolvent solver via matrix_exp step propagation.

    Computes U_dt = exp(A_gen * dt) once on GPU/CPU and propagates psi_{k+1} = U_dt @ psi_k
    across quadrature points, matching solve_krylov_resolvent to machine precision.
    """
    import torch

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    A_gen, exp_w, t_max, nq = _build_resolvent_quadrature(
        subg, cfg, num_quad_points, tail_eps, max_excess_eta=max_excess_eta
    )
    dt = t_max / nq
    psi = torch.as_tensor(_effective_seed_state(subg, cfg), dtype=torch.complex128, device=dev)
    A_dense = torch.as_tensor(A_gen.toarray(), dtype=torch.complex128, device=dev)
    U_dt = torch.linalg.matrix_exp(A_dense * dt)
    exp_w_t = torch.as_tensor(exp_w, dtype=torch.float64, device=dev)

    pi = torch.zeros(subg.num_nodes, dtype=torch.float64, device=dev)
    for k in range(nq + 1):
        pi += exp_w_t[k] * (psi.real * psi.real + psi.imag * psi.imag)
        if k < nq:
            psi = U_dt @ psi

    pi_np = torch.clamp(pi, min=0.0).detach().cpu().numpy()
    s = float(pi_np.sum())
    return pi_np / s if s > 0 else subg.seed_vec.copy()


def solve_resolvent_sparse_torch(
    subg: QuerySubgraph,
    cfg: DCQWConfig,
    num_quad_points: Optional[int] = None,
    tail_eps: float = 1e-3,
    device: Optional[str] = None,
    dtype: str = "complex128",
    max_excess_eta: Optional[float] = None,
    taylor_order: int = 12,
    krylov_dim: int = 20,
    return_stats: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, float]]]:
    """O(nnz_q * K)-time zero-sync restarted Sparse Arnoldi Krylov resolvent solver.

    Splits A_gen into real and imaginary PyTorch sparse-CSR blocks to ensure portable execution
    across CPU and CUDA GPUs (without requiring complex sparse-CSR CUDA kernels).
    Applies identical optional `max_excess_eta` clamping as `solve_resolvent_torch`.
    """
    import torch

    del taylor_order  # Preserved in signature for API backwards compatibility
    if dtype not in ("complex128", "complex64"):
        raise ValueError(f"Unsupported dtype={dtype}; choose 'complex128' or 'complex64'.")
    real_torch_dtype = torch.float64 if dtype == "complex128" else torch.float32
    c_torch_dtype = torch.complex128 if dtype == "complex128" else torch.complex64
    real_np_dtype = np.float64 if dtype == "complex128" else np.float32

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    A_gen, exp_w, t_max, nq = _build_resolvent_quadrature(
        subg, cfg, num_quad_points, tail_eps, max_excess_eta=max_excess_eta
    )
    dt = t_max / nq
    n = subg.num_nodes

    norm_1 = float(sp.linalg.norm(A_gen, 1)) if A_gen.nnz > 0 else 0.0
    norm_inf = float(sp.linalg.norm(A_gen, np.inf)) if A_gen.nnz > 0 else 0.0
    norm_bound = float(np.sqrt(max(0.0, norm_1 * norm_inf)))

    A_re = A_gen.real.tocsr().astype(real_np_dtype)
    A_im = A_gen.imag.tocsr().astype(real_np_dtype)
    A_re_T = A_re.T.tocsr().astype(real_np_dtype)
    A_im_T = A_im.T.tocsr().astype(real_np_dtype)

    def _to_csr(mat: sp.csr_matrix) -> "torch.Tensor":
        return torch.sparse_csr_tensor(
            torch.as_tensor(mat.indptr, dtype=torch.int64, device=dev),
            torch.as_tensor(mat.indices, dtype=torch.int64, device=dev),
            torch.as_tensor(mat.data, dtype=real_torch_dtype, device=dev),
            size=(n, n),
            device=dev,
        )

    A_re_t = _to_csr(A_re)
    A_im_t = _to_csr(A_im)
    A_re_T_t = _to_csr(A_re_T)
    A_im_T_t = _to_csr(A_im_T)

    def _spmv_complex(v_c: "torch.Tensor") -> "torch.Tensor":
        re_out = torch.mv(A_re_t, v_c.real) - torch.mv(A_im_t, v_c.imag)
        im_out = torch.mv(A_re_t, v_c.imag) + torch.mv(A_im_t, v_c.real)
        return torch.complex(re_out, im_out)

    def _spmv_adjoint(v_c: "torch.Tensor") -> "torch.Tensor":
        re_out = torch.mv(A_re_T_t, v_c.real) + torch.mv(A_im_T_t, v_c.imag)
        im_out = torch.mv(A_re_T_t, v_c.imag) - torch.mv(A_im_T_t, v_c.real)
        return torch.complex(re_out, im_out)

    # 8-step power iteration on A^H A to estimate ||A_gen||_2 without star-hub L1/Linf blowup
    if A_gen.nnz == 0 or n == 0:
        rho_2_est = norm_bound
    else:
        deg_w = np.diff(A_gen.indptr).astype(real_np_dtype) + np.float64(1e-3)
        v_pow_np = np.sqrt(deg_w)
        v_pow_np /= max(1e-30, float(np.linalg.norm(v_pow_np)))
        v_pow = torch.as_tensor(v_pow_np, dtype=real_torch_dtype, device=dev).to(c_torch_dtype)
        for _ in range(8):
            w_p = _spmv_adjoint(_spmv_complex(v_pow))
            nrm_p = torch.linalg.norm(w_p)
            v_pow = w_p / torch.clamp(nrm_p, min=1e-30)
        av_nrm = float(torch.linalg.norm(_spmv_complex(v_pow)).item())
        rho_2_est = min(norm_bound, av_nrm * 1.10) if norm_bound > 0.0 else av_nrm

    substeps_s = max(1, int(np.ceil(dt * rho_2_est / 8.0)))
    h_sub = dt / float(substeps_s)
    m = max(1, min(int(krylov_dim), n))

    psi0 = _effective_seed_state(subg, cfg)
    psi = torch.as_tensor(
        psi0.real.astype(real_np_dtype) + 1j * psi0.imag.astype(real_np_dtype),
        dtype=c_torch_dtype,
        device=dev,
    )
    exp_w_t = torch.as_tensor(exp_w, dtype=torch.float64, device=dev)
    pi = torch.zeros(n, dtype=torch.float64, device=dev)

    V = torch.zeros((m, n), dtype=c_torch_dtype, device=dev)
    H_m = torch.zeros((m, m), dtype=c_torch_dtype, device=dev)

    for k in range(nq + 1):
        prob = (psi.real * psi.real + psi.imag * psi.imag).to(torch.float64)
        pi += exp_w_t[k] * prob
        if k < nq:
            for _ in range(substeps_s):
                V.zero_()
                H_m.zero_()
                beta = torch.linalg.norm(psi)
                V[0] = psi / torch.clamp(beta, min=1e-30)
                for j in range(m):
                    w = _spmv_complex(V[j])
                    V_sub = V[: j + 1]
                    h1 = torch.mv(V_sub.conj(), w)
                    w = w - torch.matmul(h1, V_sub)
                    h2 = torch.mv(V_sub.conj(), w)
                    w = w - torch.matmul(h2, V_sub)
                    H_m[: j + 1, j] = h1 + h2
                    if j + 1 < m:
                        h_next = torch.linalg.norm(w)
                        H_m[j + 1, j] = h_next
                        V[j + 1] = w / torch.clamp(h_next, min=1e-30)
                exp_col0 = torch.linalg.matrix_exp(H_m * h_sub)[:, 0]
                psi = beta * torch.matmul(exp_col0, V)

    pi_np = torch.clamp(pi, min=0.0).detach().cpu().numpy()
    s = float(pi_np.sum())
    pi_out = pi_np / s if s > 0 else subg.seed_vec.copy()
    if return_stats:
        eta_vec, _ = node_damping_rates(subg, cfg)
        excess = np.maximum(0.0, eta_vec - cfg.eta_0)
        if max_excess_eta is not None:
            excess = np.minimum(excess, float(max_excess_eta))
        stats = {
            "norm_bound": norm_bound,
            "spectral_norm_est": float(rho_2_est),
            "substeps_s": float(substeps_s),
            "krylov_dim": float(m),
            "quad_points": float(nq),
            "total_complex_matvecs": float(nq * substeps_s * m),
            "max_excess_eta": float(np.max(excess)) if len(excess) else 0.0,
        }
        return pi_out, stats
    return pi_out


def solve_mc_trajectories(
    subg: QuerySubgraph,
    cfg: DCQWConfig,
    n_trajectories: int = 256,
    t_max: Optional[float] = None,
    dt: float = 0.08,
    seed: int = 42,
    device: Optional[str] = None,
) -> np.ndarray:
    """GPU/PyTorch-accelerated waiting-time (Gillespie) + exact matrix_exp MCWF solver."""
    import torch

    dev = torch.device(device if (device is not None and (device != "cuda" or torch.cuda.is_available())) else ("cuda" if torch.cuda.is_available() else "cpu"))
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)

    n = subg.num_nodes
    H = (1.0 - cfg.omega) * build_chiral_hamiltonian(subg, cfg)
    P, dangling = build_transition_matrix(subg)
    eta_vec, dephase_vec = node_damping_rates(subg, cfg)
    psi_q = _effective_seed_state(subg, cfg)

    edge_rate = np.full(n, cfg.omega, dtype=np.float64)
    total_rate = edge_rate + eta_vec + dephase_vec
    A_eff = (-1j * H - 0.5 * sp.diags(total_rate, format="csr", dtype=np.complex128)).tocsr()

    U_dt = torch.linalg.matrix_exp(torch.as_tensor(A_eff.toarray(), dtype=torch.complex128, device=dev) * float(dt))
    psi_q_t = torch.as_tensor(psi_q, dtype=torch.complex128, device=dev)
    edge_rate_t = torch.as_tensor(edge_rate, dtype=torch.float64, device=dev)
    eta_vec_t = torch.as_tensor(eta_vec, dtype=torch.float64, device=dev)
    total_rate_t = torch.as_tensor(total_rate, dtype=torch.float64, device=dev)

    P_indptr, P_indices, P_data = P.indptr, P.indices, P.data
    seed_nz = np.nonzero(subg.seed_vec > 0)[0]
    seed_probs = subg.seed_vec[seed_nz]

    if t_max is None:
        t_max = max(20.0, 5.0 / cfg.eta_0)
    n_steps = max(25, int(np.ceil(t_max / dt)))
    burn_in = max(1, n_steps // 3)

    M = n_trajectories
    Psi = psi_q_t[:, None].repeat(1, M)
    r_thresh = torch.rand(M, device=dev, dtype=torch.float64, generator=gen)
    pi_accum = torch.zeros(n, dtype=torch.float64, device=dev)
    samples = 0

    for step in range(n_steps):
        Psi = U_dt @ Psi
        probs = Psi.real * Psi.real + Psi.imag * Psi.imag
        norm2 = probs.sum(dim=0)
        jump_mask = norm2 <= r_thresh
        jumped = bool(jump_mask.any().item())
        if jumped:
            idx = torch.nonzero(jump_mask, as_tuple=False).squeeze(1)
            w_all = probs[:, idx].T * total_rate_t[None, :]
            w_sums = w_all.sum(dim=1)
            zero_mask = w_sums <= 0.0
            if bool(zero_mask.any().item()):
                Psi[:, idx[zero_mask]] = psi_q_t[:, None]
            pos_idx = idx[~zero_mask]
            if pos_idx.numel() > 0:
                u_nodes = torch.multinomial(w_all[~zero_mask], 1, generator=gen).squeeze(1)
                r_chan = torch.rand(pos_idx.numel(), device=dev, dtype=torch.float64, generator=gen) * total_rate_t[u_nodes]
                er_u = edge_rate_t[u_nodes]
                et_u = eta_vec_t[u_nodes]

                edge_mask = r_chan < er_u
                reset_mask = (~edge_mask) & (r_chan < er_u + et_u)
                deph_mask = (~edge_mask) & (~reset_mask)

                if bool(reset_mask.any().item()):
                    Psi[:, pos_idx[reset_mask]] = psi_q_t[:, None]
                if bool(deph_mask.any().item()):
                    deph_trajs = pos_idx[deph_mask]
                    Psi[:, deph_trajs] = 0.0
                    Psi[u_nodes[deph_mask], deph_trajs] = 1.0
                if bool(edge_mask.any().item()):
                    edge_trajs = pos_idx[edge_mask]
                    edge_u_cpu = u_nodes[edge_mask].detach().cpu().tolist()
                    v_targets = []
                    for u in edge_u_cpu:
                        if dangling[u]:
                            v = int(rng.choice(seed_nz, p=seed_probs))
                        else:
                            s_idx, e_idx = P_indptr[u], P_indptr[u + 1]
                            v = int(rng.choice(P_indices[s_idx:e_idx], p=P_data[s_idx:e_idx]))
                        v_targets.append(v)
                    v_t = torch.as_tensor(v_targets, dtype=torch.int64, device=dev)
                    Psi[:, edge_trajs] = 0.0
                    Psi[v_t, edge_trajs] = 1.0

            r_thresh[idx] = torch.rand(idx.numel(), device=dev, dtype=torch.float64, generator=gen)
            if step >= burn_in:
                probs = Psi.real * Psi.real + Psi.imag * Psi.imag
                norm2 = probs.sum(dim=0)

        if step >= burn_in:
            pi_accum += (probs / torch.clamp(norm2, min=1e-15)[None, :]).sum(dim=1)
            samples += M

    pi = (pi_accum / max(samples, 1)).detach().cpu().numpy()
    s = float(pi.sum())
    return pi / s if s > 0 else subg.seed_vec.copy()


def solve_dcqw(
    subg: QuerySubgraph,
    cfg: DCQWConfig,
    method: str = "auto",
    **kwargs,
) -> np.ndarray:
    """Unified DCQW dispatcher selecting exact, Krylov resolvent, or MC trajectories."""
    if method == "exact":
        return solve_exact_liouvillian(subg, cfg, **kwargs)
    if method == "resolvent":
        return solve_krylov_resolvent(subg, cfg, **kwargs)
    if method == "mc":
        return solve_mc_trajectories(subg, cfg, **kwargs)
    if method != "auto":
        raise ValueError(f"Unknown solver method: {method}")

    if subg.num_nodes <= 32:
        return solve_exact_liouvillian(subg, cfg)
    if cfg.omega == 0.0 and cfg.lambda_0 == 0.0:
        return solve_krylov_resolvent(subg, cfg)
    return solve_mc_trajectories(subg, cfg)
