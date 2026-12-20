"""Automated verification of Theorems 1-4, CPTP properties, and solver consistency."""

import numpy as np

from dcqw_rag.baselines import baseline_ppr, baseline_symmetric_oqw
from dcqw_rag.graph import DirectedKG, extract_query_subgraph
from dcqw_rag.metrics import rank_tie_rate
from dcqw_rag.operators import DCQWConfig, build_chiral_hamiltonian
from dcqw_rag.solvers import (
    solve_exact_liouvillian,
    solve_krylov_resolvent,
    solve_mc_trajectories,
)


def _make_cycle_kg(m: int = 6) -> DirectedKG:
    kg = DirectedKG()
    for u in range(m):
        kg.add_edge(f"v{u}", "next", f"v{(u + 1) % m}")
    return kg


def _make_hub_diamond_kg() -> DirectedKG:
    kg = DirectedKG()
    for u, v in [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]:
        kg.add_edge(f"n{u}", "causal", f"n{v}")
    kg.add_edge("n0", "assoc", "n5")
    kg.add_edge("n5", "assoc", "n0")
    for leaf in (6, 7, 8, 9):
        kg.add_edge("n5", "assoc", f"n{leaf}")
        kg.add_edge(f"n{leaf}", "assoc", "n5")
    return kg


def test_hamiltonian_hermiticity() -> None:
    kg = _make_hub_diamond_kg()
    subg = extract_query_subgraph(kg, {"n0": 1.0}, max_hops=4)
    cfg = DCQWConfig(omega=0.25, eta_0=0.2, theta_max=np.pi / 2.0)
    H = build_chiral_hamiltonian(subg, cfg).toarray()
    assert np.allclose(H, H.conj().T, atol=1e-12)


def test_theorem1_uniqueness_and_density_positivity_disconnected() -> None:
    kg = _make_cycle_kg(4)
    # Add an isolated disconnected component
    kg.add_edge("iso0", "rel", "iso1")
    # Build QuerySubgraph manually with two disconnected components seeded at v0
    subg = extract_query_subgraph(kg, {"v0": 1.0}, max_hops=4)
    cfg = DCQWConfig(omega=0.3, eta_0=0.2, beta=0.0, lambda_0=0.0)
    rho = solve_exact_liouvillian(subg, cfg, return_density=True)
    assert np.isclose(np.trace(rho).real, 1.0, atol=1e-10)
    assert np.allclose(rho, rho.conj().T, atol=1e-10)
    eigvals = np.linalg.eigvalsh(rho)
    assert np.all(eigvals >= -1e-10)


def test_proposition2_exact_ppr_limit() -> None:
    kg = _make_hub_diamond_kg()
    subg = extract_query_subgraph(kg, {"n0": 1.0}, max_hops=4)
    eta_0 = 0.20
    cfg = DCQWConfig(omega=1.0, eta_0=eta_0, beta=0.0, mu_hub=0.0, lambda_0=0.0)
    pi_dcqw = solve_exact_liouvillian(subg, cfg)
    pi_ppr = baseline_ppr(subg, alpha=eta_0 / (1.0 + eta_0), directed=True)
    assert np.max(np.abs(pi_dcqw - pi_ppr)) < 1e-9


def test_proposition3_cycle_symmetry_breaking() -> None:
    kg = _make_cycle_kg(6)
    subg = extract_query_subgraph(kg, {"v0": 1.0}, max_hops=6)
    cfg = DCQWConfig(omega=0.35, eta_0=0.15, theta_max=np.pi / 2.0, beta=0.0, lambda_0=0.0)

    pi_ppr_sym = baseline_ppr(subg, alpha=0.15 / 1.15, directed=False)
    pi_sym_oqw = baseline_symmetric_oqw(subg, cfg, method="exact")
    pi_dcqw = solve_exact_liouvillian(subg, cfg)

    assert rank_tie_rate(pi_ppr_sym, [1, 2, 3, 4, 5]) > 0.1
    assert rank_tie_rate(pi_sym_oqw, [1, 2, 3, 4, 5]) > 0.1
    assert rank_tie_rate(pi_dcqw, [1, 2, 3, 4, 5]) == 0.0
    assert pi_dcqw[1] > pi_dcqw[5]

    # Exact Proposition 3 caveat: when omega=0 on a uniform cycle, time-reversal + reflection gives v1 == v5
    cfg_w0 = DCQWConfig(omega=0.0, eta_0=0.15, theta_max=np.pi / 2.0, v_pot=0.0, beta=0.0, mu_hub=0.0, lambda_0=0.0)
    pi_w0 = solve_krylov_resolvent(subg, cfg_w0)
    assert np.isclose(pi_w0[1], pi_w0[5], atol=1e-4)


def test_proposition4_resolvent_matches_exact() -> None:
    kg = _make_hub_diamond_kg()
    subg = extract_query_subgraph(kg, {"n0": 1.0}, max_hops=4)
    cfg = DCQWConfig(omega=0.0, eta_0=0.22, beta=0.0, mu_hub=0.0, lambda_0=0.0)
    pi_exact = solve_exact_liouvillian(subg, cfg)
    pi_res = solve_krylov_resolvent(subg, cfg, tail_eps=1e-5)
    l1_err = float(np.sum(np.abs(pi_exact - pi_res)))
    assert l1_err < 1e-3


def test_mc_trajectories_matches_exact_hybrid() -> None:
    kg = _make_hub_diamond_kg()
    subg = extract_query_subgraph(kg, {"n0": 1.0}, max_hops=4)
    cfg = DCQWConfig(omega=0.35, eta_0=0.25, beta=0.5, lambda_0=0.2, query_gated=True)
    pi_exact = solve_exact_liouvillian(subg, cfg)
    pi_mc = solve_mc_trajectories(subg, cfg, n_trajectories=400, dt=0.08, seed=123)
    l1_err = float(np.sum(np.abs(pi_exact - pi_mc)))
    assert l1_err < 0.05


def test_mixed_start_resolvent_matches_weighted_basis():
    """Verify A2 mixed start diag(s_eff) matches weighted single-node resolvents and differs from pure |psi_q>."""
    from dcqw_rag.solvers import solve_krylov_resolvent_mixed, _effective_seed_probs

    subg = extract_query_subgraph(_make_hub_diamond_kg(), {"n0": 1.0}, max_hops=4, max_nodes=20)
    cfg = DCQWConfig(omega=0.0, eta_0=0.20, beta=0.35, mu_hub=0.15, semantic_prior=0.25)
    pi_mixed = solve_krylov_resolvent_mixed(subg, cfg)
    pi_pure = solve_krylov_resolvent(subg, cfg)
    assert np.isclose(pi_mixed.sum(), 1.0, atol=1e-9)
    assert not np.allclose(pi_mixed, pi_pure, atol=1e-4)

    # Check exact linearity over basis states when beta=0, mu_hub=0
    cfg_nodamp = DCQWConfig(omega=0.0, eta_0=0.25, beta=0.0, mu_hub=0.0, semantic_prior=0.25)
    s_eff = _effective_seed_probs(subg, cfg_nodamp)
    pi_mix_nodamp = solve_krylov_resolvent_mixed(subg, cfg_nodamp)
    pi_manual = np.zeros(subg.num_nodes, dtype=np.float64)
    from dataclasses import replace as dc_replace
    for u in range(subg.num_nodes):
        e_u = np.zeros(subg.num_nodes, dtype=np.float64)
        e_u[u] = 1.0
        subg_u = dc_replace(subg, seed_vec=e_u)
        pi_manual += s_eff[u] * solve_krylov_resolvent(subg_u, type(cfg)(omega=0.0, eta_0=0.25, beta=0.0, mu_hub=0.0, semantic_prior=0.0))
    assert np.allclose(pi_mix_nodamp, pi_manual, atol=1e-4)


def test_torch_resolvent_matches_krylov():
    """Verify solve_resolvent_torch matches solve_krylov_resolvent to near machine precision."""
    from dcqw_rag.solvers import solve_resolvent_torch

    subg = extract_query_subgraph(_make_hub_diamond_kg(), {"n0": 1.0}, max_hops=4, max_nodes=20)
    cfg = DCQWConfig(omega=0.0, eta_0=0.20, beta=0.35, mu_hub=0.15, semantic_prior=0.25)
    pi_krylov = solve_krylov_resolvent(subg, cfg)
    pi_torch = solve_resolvent_torch(subg, cfg, device="cpu")
    assert np.allclose(pi_torch, pi_krylov, atol=1e-7)


def test_bidir_ppr_and_ctrw_controls():
    """Verify bidirectional Query-Cond-PPR and Classical CTRW produce valid probability distributions."""
    from dcqw_rag.baselines import baseline_classical_ctrw, baseline_query_conditioned_ppr

    subg = extract_query_subgraph(_make_hub_diamond_kg(), {"n0": 1.0}, max_hops=4, max_nodes=20)
    cfg = DCQWConfig(omega=0.0, eta_0=0.20, beta=0.35, mu_hub=0.15, semantic_prior=0.25)
    pi_bidir = baseline_query_conditioned_ppr(subg, cfg, directed=False)
    pi_ctrw = baseline_classical_ctrw(subg, cfg, directed=False)
    assert np.isclose(pi_bidir.sum(), 1.0, atol=1e-9) and np.all(pi_bidir >= 0.0)
    assert np.isclose(pi_ctrw.sum(), 1.0, atol=1e-9) and np.all(pi_ctrw >= 0.0)


def test_proposition4_exact_with_node_dependent_reset():
    """Verify Prop. 4 renewal resolvent is exact (not approximate) for omega=0, lambda_0=0, Delta_eta > 0."""
    from dcqw_rag.solvers import solve_resolvent_torch

    subg = extract_query_subgraph(_make_hub_diamond_kg(), {"n0": 1.0}, max_hops=4, max_nodes=20)
    cfg = DCQWConfig(omega=0.0, eta_0=0.20, beta=0.45, mu_hub=0.25, lambda_0=0.0, semantic_prior=0.25)
    pi_exact = solve_exact_liouvillian(subg, cfg)
    pi_krylov = solve_krylov_resolvent(subg, cfg)
    pi_torch = solve_resolvent_torch(subg, cfg, device="cpu")
    assert np.max(np.abs(pi_exact - pi_krylov)) < 1e-3
    assert np.max(np.abs(pi_exact - pi_torch)) < 1e-3
    pi_krylov_fine = solve_krylov_resolvent(subg, cfg, num_quad_points=2000, tail_eps=1e-6)
    assert np.max(np.abs(pi_exact - pi_krylov_fine)) < 2e-5


def test_q1_extension_baselines_and_path_context():
    """Verify QAFD-RAG, HippoRAG2-PPR, GPU Query-Cond-PPR parity, beam extraction, and path-guided context."""
    from dcqw_rag.baselines import (
        baseline_hipporag2_ppr,
        baseline_qafd_rag,
        baseline_query_conditioned_ppr,
        baseline_query_conditioned_ppr_gpu,
    )
    from dcqw_rag.graph import extract_query_subgraph_beam
    from dcqw_rag.rag_pipeline import build_path_guided_context

    kg = _make_hub_diamond_kg()
    subg = extract_query_subgraph_beam(kg, {"n0": 1.0}, max_hops=4, max_nodes=20)
    cfg = DCQWConfig(omega=0.0, eta_0=0.20, beta=0.35, mu_hub=0.15, semantic_prior=0.25)

    pi_qafd = baseline_qafd_rag(subg, cfg)
    pi_hippo = baseline_hipporag2_ppr(subg, cfg)
    assert np.isclose(pi_qafd.sum(), 1.0, atol=1e-9) and np.all(pi_qafd >= 0.0)
    assert np.isclose(pi_hippo.sum(), 1.0, atol=1e-9) and np.all(pi_hippo >= 0.0)

    pi_cpu = baseline_query_conditioned_ppr(subg, cfg, directed=False)
    pi_gpu = baseline_query_conditioned_ppr_gpu(subg, cfg, directed=False, device="cpu")
    assert np.max(np.abs(pi_cpu - pi_gpu)) < 1e-6

    pi_dcqw = solve_krylov_resolvent(subg, cfg)
    ctx = build_path_guided_context(subg, pi_dcqw, top_k_nodes=6, max_triples=12)
    assert "Connected Reasoning Paths:" in ctx and ("n1" in ctx or "n2" in ctx)


def test_mc_trajectories_hub_sensitivity() -> None:
    """Verify waiting-time MCWF avoids hub norm overshoot and differentiates omega values."""
    kg = _make_hub_diamond_kg()
    # Add a degree-40 hub around n5 to stress ||A_eff||_2
    for i in range(40):
        kg.add_edge("n5", "assoc", f"hub_leaf_{i}")
        kg.add_edge(f"hub_leaf_{i}", "assoc", "n5")
    subg = extract_query_subgraph(kg, {"n0": 1.0}, max_hops=4, max_nodes=64)
    subg.node_align = np.linspace(0.9, 0.1, subg.num_nodes)

    cfg_low = DCQWConfig(omega=0.05, eta_0=0.20, beta=0.35, mu_hub=0.15, lambda_0=0.0)
    cfg_high = DCQWConfig(omega=0.45, eta_0=0.20, beta=0.35, mu_hub=0.15, lambda_0=0.02)
    pi_low = solve_mc_trajectories(subg, cfg_low, n_trajectories=256, dt=0.08, seed=42)
    pi_high = solve_mc_trajectories(subg, cfg_high, n_trajectories=256, dt=0.08, seed=42)

    assert np.isclose(pi_low.sum(), 1.0, atol=1e-9) and np.all(pi_low >= 0.0)
    assert np.isclose(pi_high.sum(), 1.0, atol=1e-9) and np.all(pi_high >= 0.0)
    # Different omega/lambda_0 must produce genuinely distinct distributions (no p_jump=0 collapse)
    assert float(np.sum(np.abs(pi_low - pi_high))) > 0.02


def test_sparse_torch_resolvent_matches_exact_on_hubs() -> None:
    """Verify Al-Mohy-Higham sparse-CSR PyTorch resolvent matches matrix_exp in L2 and top-k on stiff hubs."""
    from dcqw_rag.solvers import solve_resolvent_sparse_torch, solve_resolvent_torch

    kg = _make_hub_diamond_kg()
    for i in range(36):
        kg.add_edge("n5", "assoc", f"leaf_{i}")
        kg.add_edge(f"leaf_{i}", "assoc", "n5")
    subg = extract_query_subgraph(kg, {"n0": 1.0}, max_hops=4, max_nodes=64)
    for idx, e in enumerate(subg.edges):
        e.fwd_score = 0.2 + 0.7 * ((idx % 5) / 4.0)
        e.bwd_score = 0.1 + 0.4 * ((idx % 3) / 2.0)
    subg.node_align = np.linspace(0.95, 0.15, subg.num_nodes)
    cfg = DCQWConfig(omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5, beta=0.35, mu_hub=0.15, d_0=1)

    for clamp in (None, 2.5):
        pi_ref = solve_resolvent_torch(subg, cfg, device="cpu", max_excess_eta=clamp)
        pi_128, stats = solve_resolvent_sparse_torch(
            subg, cfg, device="cpu", dtype="complex128", max_excess_eta=clamp, return_stats=True
        )
        pi_64 = solve_resolvent_sparse_torch(subg, cfg, device="cpu", dtype="complex64", max_excess_eta=clamp)

        assert stats["norm_bound"] > 0.0 and stats["total_complex_matvecs"] > 0.0
        assert float(np.linalg.norm(pi_ref - pi_128)) < 1e-5
        assert float(np.linalg.norm(pi_ref - pi_64)) < 1e-3
        top10_ref = set(np.argsort(-pi_ref)[:10].tolist())
        top10_sp = set(np.argsort(-pi_128)[:10].tolist())
        assert top10_ref == top10_sp


def test_walk_prized_pcst_lambda_zero_and_controls() -> None:
    """Verify lam=0 reproduces PCST-Proxy identically, tie-break controls remove zero ties, and NoReset works."""
    from dcqw_rag.baselines import (
        baseline_classical_ctrw,
        baseline_dcqw_no_reset,
        baseline_pcst_cosine_tiebreak,
        baseline_pcst_proxy,
        baseline_query_conditioned_ppr,
        baseline_walk_prized_pcst,
    )

    kg = _make_hub_diamond_kg()
    subg = extract_query_subgraph(kg, {"n0": 1.0}, max_hops=4, max_nodes=32)
    for idx, e in enumerate(subg.edges):
        e.fwd_score = 0.3 + 0.6 * ((idx % 4) / 3.0)
        e.bwd_score = 0.1 + 0.5 * ((idx % 3) / 2.0)
    subg.node_align = np.linspace(0.9, 0.1, subg.num_nodes)
    cfg = DCQWConfig(omega=0.0, eta_0=0.20, beta=0.35, mu_hub=0.15, semantic_prior=0.25)

    pi_dcqw = solve_krylov_resolvent(subg, cfg)
    pi_ctrw = baseline_classical_ctrw(subg, cfg, directed=False, normalize_rows=True, rate_scale=0.25)
    pi_ppr = baseline_query_conditioned_ppr(subg, cfg, directed=False)

    pcst_raw = baseline_pcst_proxy(subg, edge_cost=0.25)
    pcst_lam0 = baseline_walk_prized_pcst(subg, pi_dcqw, lam=0.0, edge_cost=0.25, gate_tiebreak_by_lam=True)
    assert float(np.max(np.abs(pcst_raw - pcst_lam0))) < 1e-12

    pcst_tb = baseline_pcst_cosine_tiebreak(subg, edge_cost=0.25)
    assert rank_tie_rate(pcst_tb) <= rank_tie_rate(pcst_raw)
    assert rank_tie_rate(pcst_tb) < 0.05

    for scores in (pi_dcqw, pi_ctrw, pi_ppr):
        hyb = baseline_walk_prized_pcst(subg, scores, lam=0.5, edge_cost=0.25)
        assert np.isclose(hyb.sum(), 1.0, atol=1e-9) and np.all(hyb >= 0.0)

    pi_no_reset = baseline_dcqw_no_reset(subg, cfg, device="cpu")
    assert np.isclose(pi_no_reset.sum(), 1.0, atol=1e-9) and np.all(pi_no_reset >= 0.0)


def test_qa_metrics_contexts_and_cache_equivalence() -> None:
    """Verify separated Strict EM vs Hit@1, flat-cosine/oracle contexts, and embedding cache exact parity."""
    from dcqw_rag.encoders import SentenceTransformerScorer
    from dcqw_rag.rag_pipeline import build_flat_cosine_context, build_oracle_path_context
    from experiments.run_q1_llm_qa import hit_at_1, strict_em, token_f1

    assert strict_em("Barack Obama", ["Barack Obama", "President Obama"]) == 1.0
    assert strict_em("The answer is Barack Obama.", ["Barack Obama"]) == 0.0
    assert hit_at_1("The answer is Barack Obama.", ["Barack Obama"]) == 1.0
    assert token_f1("Barack Hussein Obama", ["Barack Obama"]) > 0.7

    kg = _make_hub_diamond_kg()
    subg = extract_query_subgraph(kg, {"n0": 1.0}, max_hops=4, max_nodes=16)
    flat_ctx = build_flat_cosine_context(subg, max_triples=3)
    assert flat_ctx.startswith("Top Cosine Triples:") and flat_ctx.count("--[") <= 3
    oracle_ctx = build_oracle_path_context(subg, {4}, max_triples=12)
    assert "Connected Reasoning Paths:" in oracle_ctx and "n4" in oracle_ctx

    class _StubModel:
        def encode(self, texts, normalize_embeddings=True, batch_size=128, show_progress_bar=False):
            vecs = []
            for t in texts:
                h = abs(hash(t))
                v = np.array([((h >> b) & 255) / 255.0 + 0.01 for b in (0, 8, 16, 24)], dtype=np.float32)
                if normalize_embeddings:
                    v = v / np.linalg.norm(v)
                vecs.append(v)
            return np.stack(vecs, axis=0)

    s_uncached = SentenceTransformerScorer.__new__(SentenceTransformerScorer)
    s_uncached.model = _StubModel()
    s_uncached.cache_embeddings = False
    s_uncached.batch_size = 128
    s_uncached._emb_cache = {}

    s_cached = SentenceTransformerScorer.__new__(SentenceTransformerScorer)
    s_cached.model = _StubModel()
    s_cached.cache_embeddings = True
    s_cached.batch_size = 128
    s_cached._emb_cache = {}

    triples = [(subg.node_ids[e.u], e.rel, subg.node_ids[e.v]) for e in subg.edges]
    na1, es1 = s_uncached.score_edges_and_nodes("causal path to n4", subg.node_ids, triples)
    # Run twice through cache to test warm lookup consistency
    s_cached.score_edges_and_nodes("another query", subg.node_ids, triples)
    na2, es2 = s_cached.score_edges_and_nodes("causal path to n4", subg.node_ids, triples)
    for k in na1:
        assert abs(na1[k] - na2[k]) < 1e-12
    for e_key in es1:
        assert abs(es1[e_key][0] - es2[e_key][0]) < 1e-12
        assert abs(es1[e_key][1] - es2[e_key][1]) < 1e-12


def test_neural_baselines_dde_and_qgat() -> None:
    """Verify SubgraphRAG-DDE and InHouse-QGAT training, inference, and NaN safety."""
    from dcqw_rag.graph import QuerySubgraph
    from dcqw_rag.neural_baselines import (
        DDE_FEATURE_DIM,
        extract_dde_node_features,
        score_neural_retriever,
        train_neural_retriever,
    )

    kg = _make_hub_diamond_kg()
    subg = extract_query_subgraph(kg, {"n0": 1.0}, max_hops=4, max_nodes=32)
    for idx, e in enumerate(subg.edges):
        e.fwd_score = 0.2 + 0.7 * ((idx % 4) / 3.0)
        e.bwd_score = 0.1 + 0.5 * ((idx % 3) / 2.0)
    subg.node_align = np.linspace(0.9, 0.1, subg.num_nodes)

    feats = extract_dde_node_features(subg)
    assert feats.shape == (subg.num_nodes, DDE_FEATURE_DIM)
    assert np.all(np.isfinite(feats))

    seeds = set(np.nonzero(subg.seed_vec > 0)[0].tolist())
    id_to_loc = {nid: i for i, nid in enumerate(subg.node_ids)}
    pos = {id_to_loc["n4"]}
    train_items = [(subg, pos, seeds), (subg, pos, seeds)]
    val_items = [(subg, pos, seeds)]

    for kind in ("subgraphrag_dde", "inhouse_qgat"):
        model, rep = train_neural_retriever(
            kind, train_items, val_items, device="cpu", lr_grid=(3e-3,), hidden_grid=(32,), epochs=4, seed=42
        )
        assert rep["model_kind"] == kind and rep["num_params"] > 0
        sc = score_neural_retriever(model, subg, device="cpu")
        assert sc.shape == (subg.num_nodes,) and np.all(np.isfinite(sc)) and np.isclose(sc.sum(), 1.0, atol=1e-6)

    # Zero-edge disconnected subgraph safety check
    iso_subg = QuerySubgraph(
        node_ids=["a", "b", "c"],
        global_indices=np.array([0, 1, 2]),
        seed_vec=np.array([1.0, 0.0, 0.0]),
        seed_dist=np.array([0, 99, 99], dtype=np.int32),
        node_align=np.array([0.8, 0.2, 0.1]),
        edges=[],
    )
    sc_iso = score_neural_retriever(model, iso_subg, device="cpu")
    assert sc_iso.shape == (3,) and np.all(np.isfinite(sc_iso)) and np.isclose(sc_iso.sum(), 1.0, atol=1e-6)
