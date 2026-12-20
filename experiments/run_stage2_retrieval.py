"""Stage 2 Q1 Retrieval, Sparse Solver Parity, MCWF Audit, Val-Set Controls, and Hybrids Runner."""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.stats import kendalltau

from dcqw_rag.baselines import (
    baseline_classical_ctrw,
    baseline_dcqw_no_reset,
    baseline_pcst_cosine_tiebreak,
    baseline_pcst_fast,
    baseline_pcst_proxy,
    baseline_query_conditioned_ppr,
    baseline_walk_prized_pcst,
)
from dcqw_rag.encoders import LexicalTFIDFScorer, SemanticScorer, SentenceTransformerScorer
from dcqw_rag.graph import DirectedKG, QuerySubgraph, extract_query_subgraph, extract_query_subgraph_beam
from dcqw_rag.metrics import (
    mrr_score,
    ndcg_at_k,
    paired_bootstrap_test,
    rank_nodes,
    rank_tie_rate,
    recall_at_k,
)
from dcqw_rag.operators import DCQWConfig
from dcqw_rag.solvers import solve_mc_trajectories, solve_resolvent_sparse_torch, solve_resolvent_torch
from experiments.kaggle_runner import load_jsonl_queries, load_tsv_kg


def _safe_float(val: float, default: float = 0.0) -> float:
    f = float(val)
    return default if (np.isnan(f) or np.isinf(f)) else f


def _cuda_sync(device: str) -> None:
    if device == "cuda":
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()


def _holm_bonferroni(p_map: Dict[str, float]) -> Dict[str, float]:
    """Step-down Holm-Bonferroni adjustment over an explicit family of p-values."""
    if not p_map:
        return {}
    ordered = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p_val) in enumerate(ordered):
        corr = min(1.0, float(m - idx) * float(p_val))
        running_max = max(running_max, corr)
        adjusted[name] = float(running_max)
    return adjusted


def _fast_lexical_aligner(question: str):
    q_toks = set(re.findall(r"[a-z0-9]+", question.lower()))
    if not q_toks:
        return lambda _nid: 0.0

    def _align(nid: str) -> float:
        toks = set(re.findall(r"[a-z0-9]+", nid.lower().replace("_", " ")))
        if not toks:
            return 0.0
        return float(len(q_toks & toks)) / float(len(q_toks | toks))

    return _align


def _score_subgraph_once(subg: QuerySubgraph, question: str, scorer: SemanticScorer) -> QuerySubgraph:
    edge_triples = [(subg.node_ids[e.u], e.rel, subg.node_ids[e.v]) for e in subg.edges]
    node_align_map, edge_score_map = scorer.score_edges_and_nodes(question, subg.node_ids, edge_triples)
    subg.node_align = np.array([node_align_map[nid] for nid in subg.node_ids], dtype=np.float64)
    for e in subg.edges:
        e.fwd_score, e.bwd_score = edge_score_map[(subg.node_ids[e.u], e.rel, subg.node_ids[e.v])]
    return subg


def _collect_bfs_subgraphs(
    kg: DirectedKG,
    queries: List[dict],
    scorer: SemanticScorer,
    max_hops: int = 4,
    max_nodes: int = 300,
    limit: int = 0,
) -> Tuple[List[Tuple[QuerySubgraph, Set[int], Set[int]]], int]:
    """Extract and score in-subgraph BFS-capped queries once."""
    collected: List[Tuple[QuerySubgraph, Set[int], Set[int]]] = []
    considered = 0
    for item in queries:
        if limit > 0 and considered >= limit:
            break
        considered += 1
        seeds_map = {s: 1.0 for s in item["seeds"] if s in kg.node_to_idx}
        if not seeds_map:
            continue
        subg = extract_query_subgraph(
            kg, seed_scores=seeds_map, max_hops=max_hops, max_nodes=max_nodes, include_reverse_in_bfs=True
        )
        id_to_loc = {nid: i for i, nid in enumerate(subg.node_ids)}
        positives: Set[int] = {id_to_loc[a] for a in item["answers"] if a in id_to_loc}
        if not positives:
            continue
        _score_subgraph_once(subg, item["question"], scorer)
        seeds = set(np.nonzero(subg.seed_vec > 0)[0].tolist())
        collected.append((subg, positives, seeds))
        if len(collected) % 250 == 0:
            print(f"  [collect] scored {len(collected)} covered subgraphs (considered {considered}/{len(queries)})", flush=True)
    return collected, considered


def _slice_subgraph_prefix(subg_full: QuerySubgraph, cap: int) -> QuerySubgraph:
    if subg_full.num_nodes <= cap:
        return subg_full
    edges = [e for e in subg_full.edges if e.u < cap and e.v < cap]
    seed_vec = subg_full.seed_vec[:cap].copy()
    s = float(seed_vec.sum())
    if s > 0:
        seed_vec /= s
    return QuerySubgraph(
        node_ids=subg_full.node_ids[:cap],
        global_indices=subg_full.global_indices[:cap],
        seed_vec=seed_vec,
        seed_dist=subg_full.seed_dist[:cap].copy(),
        node_align=subg_full.node_align[:cap].copy(),
        edges=edges,
    )


def _top_k_jaccard(scores_a: np.ndarray, scores_b: np.ndarray, exclude: Set[int], k: int = 20) -> float:
    top_a = set(rank_nodes(scores_a, exclude=exclude)[:k].tolist())
    top_b = set(rank_nodes(scores_b, exclude=exclude)[:k].tolist())
    union = top_a | top_b
    return float(len(top_a & top_b)) / float(len(union)) if union else 1.0


def _evaluate_method_records(
    items: Sequence[Tuple[QuerySubgraph, Set[int], Set[int]]],
    method_fns: Dict[str, Callable[[int, QuerySubgraph], np.ndarray]],
    total_considered: int,
    primary_ref: str,
    sig_families: Dict[str, List[str]],
    n_boot: int,
    device: str,
) -> dict:
    methods = list(method_fns.keys())
    records: Dict[str, Dict[str, List[float]]] = {
        m: {"r1": [], "r5": [], "r20": [], "r50": [], "mrr": [], "ndcg5": [], "ties": [], "ms": []}
        for m in methods
    }
    hop_records: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        hb: {m: {"r5": [], "mrr": []} for m in methods} for hb in ("1hop", "2hop", "3hop", "4+hop")
    }

    for q_idx, (sg, positives, seeds) in enumerate(items):
        if (q_idx + 1) % 250 == 0:
            print(f"  [eval] {q_idx + 1}/{len(items)} queries evaluated", flush=True)
        cands = [i for i in range(sg.num_nodes) if i not in seeds]
        min_hop = min(int(sg.seed_dist[a]) for a in positives)
        hop_bucket = "1hop" if min_hop <= 1 else ("2hop" if min_hop == 2 else ("3hop" if min_hop == 3 else "4+hop"))
        for m in methods:
            _cuda_sync(device)
            t0 = time.perf_counter()
            scores = method_fns[m](q_idx, sg)
            _cuda_sync(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            r1 = recall_at_k(scores, positives, k=1, exclude=seeds)
            r5 = recall_at_k(scores, positives, k=5, exclude=seeds)
            r20 = recall_at_k(scores, positives, k=20, exclude=seeds)
            r50 = recall_at_k(scores, positives, k=50, exclude=seeds)
            mrr = mrr_score(scores, positives, exclude=seeds)
            ndcg5 = ndcg_at_k(scores, positives, k=5, exclude=seeds)
            tie = rank_tie_rate(scores, cands)

            records[m]["r1"].append(r1)
            records[m]["r5"].append(r5)
            records[m]["r20"].append(r20)
            records[m]["r50"].append(r50)
            records[m]["mrr"].append(mrr)
            records[m]["ndcg5"].append(ndcg5)
            records[m]["ties"].append(tie)
            records[m]["ms"].append(dt_ms)

            hop_records[hop_bucket][m]["r5"].append(r5)
            hop_records[hop_bucket][m]["mrr"].append(mrr)

    evaluated = len(items)
    cov = float(evaluated) / float(max(1, total_considered))
    summary = {}
    for m in methods:
        s_map = {k: float(np.mean(v)) if v else 0.0 for k, v in records[m].items()}
        s_map["all_query_mrr"] = s_map["mrr"] * cov
        s_map["all_query_r5"] = s_map["r5"] * cov
        summary[m] = s_map

    sig_out: Dict[str, dict] = {}
    for fam_name, comps in sig_families.items():
        if fam_name not in methods or evaluated == 0:
            continue
        ref_arr = np.asarray(records[fam_name]["mrr"], dtype=np.float64)
        raw_p: Dict[str, float] = {}
        fam_stats: Dict[str, dict] = {}
        for comp in comps:
            if comp not in methods or comp == fam_name:
                continue
            d, lo, hi, p = paired_bootstrap_test(
                ref_arr, np.asarray(records[comp]["mrr"], dtype=np.float64), n_boot=n_boot, seed=42
            )
            fam_stats[comp] = {"delta_mrr": d, "ci95": [lo, hi], "p": p}
            raw_p[comp] = p
        holm = _holm_bonferroni(raw_p)
        for comp, p_adj in holm.items():
            fam_stats[comp]["p_holm"] = p_adj
        key = "significance_vs_dcqw_resolvent" if fam_name == primary_ref else "significance_vs_dcqw_prized_pcst"
        sig_out[key] = fam_stats

    hops_out = {
        hb: {
            "count": len(hop_records[hb][methods[0]]["mrr"]) if methods else 0,
            "methods": {
                m: {k: float(np.mean(v)) if v else 0.0 for k, v in hop_records[hb][m].items()}
                for m in methods
            },
        }
        for hb in hop_records
    }
    return {
        "total_queries": total_considered,
        "evaluated_queries": evaluated,
        "coverage": cov,
        "summary": summary,
        "hops": hops_out,
        **sig_out,
    }


def run_preflight(
    kg: DirectedKG,
    queries: List[dict],
    scorer_kind: str,
    model_name: str,
    device: str,
    n_check: int,
    out_dir: Path,
) -> dict:
    """Environment, pcst_fast availability, and 50-query BGE cache equivalence preflight."""
    import torch

    cuda_avail = torch.cuda.is_available()
    dev_name = torch.cuda.get_device_name(0) if cuda_avail else "cpu"
    cap_tuple = list(torch.cuda.get_device_capability(0)) if cuda_avail else []
    try:
        import pcst_fast  # noqa: F401

        has_pcst_fast = True
    except ImportError:
        has_pcst_fast = False

    bge_cache_check: dict = {"checked_queries": 0, "skipped": True}
    if scorer_kind == "dense" and n_check > 0:
        s_uncached = SentenceTransformerScorer(model_name=model_name, device=device, cache_embeddings=False)
        s_cached = SentenceTransformerScorer(model_name=model_name, device=device, cache_embeddings=True)
        checked = 0
        max_node_diff = 0.0
        max_edge_diff = 0.0
        jaccards: List[float] = []
        for item in queries:
            if checked >= n_check:
                break
            seeds_map = {s: 1.0 for s in item["seeds"] if s in kg.node_to_idx}
            if not seeds_map:
                continue
            sg = extract_query_subgraph(kg, seed_scores=seeds_map, max_hops=4, max_nodes=300, include_reverse_in_bfs=True)
            id_to_loc = {nid: i for i, nid in enumerate(sg.node_ids)}
            if not any(a in id_to_loc for a in item["answers"]):
                continue
            triples = [(sg.node_ids[e.u], e.rel, sg.node_ids[e.v]) for e in sg.edges]
            na_u, es_u = s_uncached.score_edges_and_nodes(item["question"], sg.node_ids, triples)
            na_c, es_c = s_cached.score_edges_and_nodes(item["question"], sg.node_ids, triples)
            for nid in sg.node_ids:
                max_node_diff = max(max_node_diff, abs(float(na_u[nid]) - float(na_c[nid])))
            for tr in triples:
                fu, bu = es_u[tr]
                fc, bc = es_c[tr]
                max_edge_diff = max(max_edge_diff, abs(float(fu) - float(fc)), abs(float(bu) - float(bc)))

            # Verify downstream ranking parity on top-20 nodes
            arr_u = np.array([na_u[nid] for nid in sg.node_ids], dtype=np.float64)
            arr_c = np.array([na_c[nid] for nid in sg.node_ids], dtype=np.float64)
            seeds = set(np.nonzero(sg.seed_vec > 0)[0].tolist())
            jaccards.append(_top_k_jaccard(arr_u, arr_c, exclude=seeds, k=20))
            checked += 1

        min_j = float(min(jaccards)) if jaccards else 1.0
        bge_cache_check = {
            "checked_queries": checked,
            "skipped": False,
            "max_node_align_diff": float(max_node_diff),
            "max_edge_score_diff": float(max_edge_diff),
            "min_top20_jaccard": min_j,
            "passed": bool(max_node_diff < 1e-5 and max_edge_diff < 1e-5 and min_j == 1.0),
        }

    out = {
        "torch_version": torch.__version__,
        "cuda_available": bool(cuda_avail),
        "gpu_name": dev_name,
        "cuda_capability": cap_tuple,
        "has_pcst_fast": has_pcst_fast,
        "bge_cache_equivalence": bge_cache_check,
    }
    (out_dir / "stage2_preflight.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_sparse_solver_audit(
    kg: DirectedKG,
    queries: List[dict],
    scorer: SemanticScorer,
    caps: Sequence[int],
    limit: int,
    device: str,
    out_dir: Path,
) -> dict:
    """Parity, spectral stiffness, and wall-clock latency audit for sparse vs exact CUDA resolvent."""
    cfg_res = DCQWConfig(
        omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5,
        beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.0,
        norm_degree=False, semantic_prior=0.25, query_gated=True,
    )
    caps_sorted = sorted(int(c) for c in caps)
    max_cap = max(caps_sorted)
    per_cap: Dict[int, Dict[str, List[float]]] = {
        c: {
            "l2_c128": [], "top20_c128": [], "tau_c128": [],
            "l2_c64": [], "top20_c64": [], "tau_c64": [],
            "dense_ms": [], "sparse_c128_ms": [], "sparse_c64_ms": [],
            "norm_bound": [], "spectral_norm_est": [], "substeps_s": [], "complex_matvecs": [],
            "clamped_l2_c128": [], "clamped_c128_ms": [],
        }
        for c in caps_sorted
    }
    hub_records_max_cap: List[dict] = []

    kept = 0
    for q_idx, item in enumerate(queries):
        if limit > 0 and kept >= limit:
            break
        seeds_map = {s: 1.0 for s in item["seeds"] if s in kg.node_to_idx}
        if not seeds_map:
            continue
        subg_max = extract_query_subgraph_beam(
            kg,
            seed_scores=seeds_map,
            max_hops=4,
            max_nodes=max_cap,
            include_reverse_in_bfs=True,
            node_aligner=_fast_lexical_aligner(item["question"]),
        )
        id_to_loc_max = {nid: i for i, nid in enumerate(subg_max.node_ids)}
        if not any(a in id_to_loc_max for a in item["answers"]):
            continue
        _score_subgraph_once(subg_max, item["question"], scorer)
        kept += 1
        if kept % 20 == 0:
            print(f"  [sparse_audit] {kept}/{limit} queries audited", flush=True)

        for c in caps_sorted:
            sg = _slice_subgraph_prefix(subg_max, c)
            seeds = set(np.nonzero(sg.seed_vec > 0)[0].tolist())

            _cuda_sync(device)
            t0 = time.perf_counter()
            pi_ref = solve_resolvent_torch(sg, cfg_res, device=device)
            _cuda_sync(device)
            dense_ms = (time.perf_counter() - t0) * 1000.0

            _cuda_sync(device)
            t0 = time.perf_counter()
            pi_128, st_128 = solve_resolvent_sparse_torch(
                sg, cfg_res, device=device, dtype="complex128", return_stats=True
            )
            _cuda_sync(device)
            sp128_ms = (time.perf_counter() - t0) * 1000.0

            _cuda_sync(device)
            t0 = time.perf_counter()
            pi_64, _ = solve_resolvent_sparse_torch(
                sg, cfg_res, device=device, dtype="complex64", return_stats=True
            )
            _cuda_sync(device)
            sp64_ms = (time.perf_counter() - t0) * 1000.0

            # Identical clamp parity check (max_excess_eta=10.0 on BOTH reference and sparse solver)
            pi_clamp_ref = solve_resolvent_torch(sg, cfg_res, device=device, max_excess_eta=10.0)
            _cuda_sync(device)
            t0 = time.perf_counter()
            pi_clamp_sp = solve_resolvent_sparse_torch(
                sg, cfg_res, device=device, dtype="complex128", max_excess_eta=10.0, return_stats=False
            )
            _cuda_sync(device)
            clamp_ms = (time.perf_counter() - t0) * 1000.0

            l2_128 = float(np.linalg.norm(pi_ref - pi_128))
            l2_64 = float(np.linalg.norm(pi_ref - pi_64))
            j_128 = _top_k_jaccard(pi_ref, pi_128, exclude=seeds, k=20)
            j_64 = _top_k_jaccard(pi_ref, pi_64, exclude=seeds, k=20)
            tau_128 = _safe_float(kendalltau(pi_ref, pi_128).statistic)
            tau_64 = _safe_float(kendalltau(pi_ref, pi_64).statistic)
            l2_clamp = float(np.linalg.norm(pi_clamp_ref - pi_clamp_sp))

            rec = per_cap[c]
            rec["l2_c128"].append(l2_128)
            rec["top20_c128"].append(j_128)
            rec["tau_c128"].append(tau_128)
            rec["l2_c64"].append(l2_64)
            rec["top20_c64"].append(j_64)
            rec["tau_c64"].append(tau_64)
            rec["dense_ms"].append(dense_ms)
            rec["sparse_c128_ms"].append(sp128_ms)
            rec["sparse_c64_ms"].append(sp64_ms)
            rec["norm_bound"].append(float(st_128["norm_bound"]))
            rec["spectral_norm_est"].append(float(st_128.get("spectral_norm_est", st_128["norm_bound"])))
            rec["substeps_s"].append(float(st_128["substeps_s"]))
            rec["complex_matvecs"].append(float(st_128["total_complex_matvecs"]))
            rec["clamped_l2_c128"].append(l2_clamp)
            rec["clamped_c128_ms"].append(clamp_ms)

            if c == max_cap:
                deg = np.zeros(sg.num_nodes, dtype=np.int32)
                for e in sg.edges:
                    deg[e.u] += 1
                    deg[e.v] += 1
                hub_records_max_cap.append({
                    "query_idx": q_idx,
                    "num_nodes": sg.num_nodes,
                    "num_edges": len(sg.edges),
                    "max_deg": int(deg.max()) if sg.num_nodes > 0 else 0,
                    "norm_bound": float(st_128["norm_bound"]),
                    "spectral_norm_est": float(st_128.get("spectral_norm_est", st_128["norm_bound"])),
                    "substeps_s": float(st_128["substeps_s"]),
                    "total_complex_matvecs": float(st_128["total_complex_matvecs"]),
                    "l2_err_c128": l2_128,
                    "top20_jaccard_c128": j_128,
                    "dense_ms": dense_ms,
                    "sparse_c128_ms": sp128_ms,
                    "sparse_c64_ms": sp64_ms,
                })

    hub_records_max_cap.sort(key=lambda r: (r["max_deg"], r["norm_bound"]), reverse=True)
    summary_by_cap = {}
    for c in caps_sorted:
        rec = per_cap[c]
        summary_by_cap[str(c)] = {
            "evaluated": len(rec["l2_c128"]),
            "mean_l2_err_c128": float(np.mean(rec["l2_c128"])) if rec["l2_c128"] else 0.0,
            "max_l2_err_c128": float(np.max(rec["l2_c128"])) if rec["l2_c128"] else 0.0,
            "mean_top20_jaccard_c128": float(np.mean(rec["top20_c128"])) if rec["top20_c128"] else 0.0,
            "min_top20_jaccard_c128": float(np.min(rec["top20_c128"])) if rec["top20_c128"] else 0.0,
            "mean_kendall_tau_c128": float(np.mean(rec["tau_c128"])) if rec["tau_c128"] else 0.0,
            "mean_l2_err_c64": float(np.mean(rec["l2_c64"])) if rec["l2_c64"] else 0.0,
            "mean_top20_jaccard_c64": float(np.mean(rec["top20_c64"])) if rec["top20_c64"] else 0.0,
            "mean_kendall_tau_c64": float(np.mean(rec["tau_c64"])) if rec["tau_c64"] else 0.0,
            "dense_ms": float(np.mean(rec["dense_ms"])) if rec["dense_ms"] else 0.0,
            "sparse_c128_ms": float(np.mean(rec["sparse_c128_ms"])) if rec["sparse_c128_ms"] else 0.0,
            "sparse_c64_ms": float(np.mean(rec["sparse_c64_ms"])) if rec["sparse_c64_ms"] else 0.0,
            "mean_norm_bound": float(np.mean(rec["norm_bound"])) if rec["norm_bound"] else 0.0,
            "max_norm_bound": float(np.max(rec["norm_bound"])) if rec["norm_bound"] else 0.0,
            "mean_spectral_norm": float(np.mean(rec["spectral_norm_est"])) if rec["spectral_norm_est"] else 0.0,
            "max_spectral_norm": float(np.max(rec["spectral_norm_est"])) if rec["spectral_norm_est"] else 0.0,
            "mean_complex_matvecs": float(np.mean(rec["complex_matvecs"])) if rec["complex_matvecs"] else 0.0,
            "max_complex_matvecs": float(np.max(rec["complex_matvecs"])) if rec["complex_matvecs"] else 0.0,
            "clamped_c128_l2_err": float(np.mean(rec["clamped_l2_c128"])) if rec["clamped_l2_c128"] else 0.0,
            "clamped_c128_ms": float(np.mean(rec["clamped_c128_ms"])) if rec["clamped_c128_ms"] else 0.0,
        }

    out = {
        "evaluated_queries": kept,
        "summary_by_cap": summary_by_cap,
        "top10_heaviest_hub_subgraphs": hub_records_max_cap[:10],
    }
    (out_dir / "stage2_sparse_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_mcwf_audit(
    subgs: Sequence[Tuple[QuerySubgraph, Set[int], Set[int]]],
    n_traj: int,
    device: str,
    out_dir: Path,
) -> dict:
    """Re-run converged waiting-time MCWF sweep over (omega, lambda_0) vs omega=0 and omega=1."""
    base_cfg = DCQWConfig(
        omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5,
        beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.0,
        norm_degree=False, semantic_prior=0.25, query_gated=True,
    )
    ref_scores = [solve_resolvent_torch(sg, base_cfg, device=device) for sg, _, _ in subgs]

    def _eval_scores(name: str, omega: float, lam: float, n_tr: int, scores_list: List[np.ndarray]) -> dict:
        r1s, r5s, mrrs, ndcgs, l1s = [], [], [], [], []
        for idx, ((sg, pos, seeds), sc) in enumerate(zip(subgs, scores_list)):
            r1s.append(recall_at_k(sc, pos, 1, exclude=seeds))
            r5s.append(recall_at_k(sc, pos, 5, exclude=seeds))
            mrrs.append(mrr_score(sc, pos, exclude=seeds))
            ndcgs.append(ndcg_at_k(sc, pos, 5, exclude=seeds))
            l1s.append(float(np.sum(np.abs(sc - ref_scores[idx]))))
        return {
            "label": name,
            "omega": omega,
            "lambda_0": lam,
            "n_trajectories": n_tr,
            "r1": float(np.mean(r1s)) if r1s else 0.0,
            "r5": float(np.mean(r5s)) if r5s else 0.0,
            "mrr": float(np.mean(mrrs)) if mrrs else 0.0,
            "ndcg5": float(np.mean(ndcgs)) if ndcgs else 0.0,
            "mean_l1_from_omega0": float(np.mean(l1s)) if l1s else 0.0,
        }

    rows = [_eval_scores("DCQW-Resolvent (omega=0)", 0.0, 0.0, 0, ref_scores)]
    for om in (0.05, 0.10, 0.20):
        for lam in (0.0, 0.02):
            cfg_mc = replace(base_cfg, omega=om, lambda_0=lam)
            sc_list = [solve_mc_trajectories(sg, cfg_mc, n_trajectories=n_traj, seed=42, device=device) for sg, _, _ in subgs]
            row = _eval_scores(f"MCWF(omega={om},lam={lam})", om, lam, n_traj, sc_list)
            rows.append(row)
            print(f"  [mcwf] omega={om} lam={lam} MRR={row['mrr']:.4f} R@5={row['r5']:.4f} L1={row['mean_l1_from_omega0']:.4f}", flush=True)

    ppr_scores = [baseline_query_conditioned_ppr(sg, base_cfg, directed=True) for sg, _, _ in subgs]
    rows.append(_eval_scores("Query-Cond-PPR-Dir (omega=1)", 1.0, 0.0, 0, ppr_scores))

    out = {"evaluated_queries": len(subgs), "n_trajectories": n_traj, "sweep": rows}
    (out_dir / "stage2_mcwf_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_val_tuning_and_full_test(
    dataset_name: str,
    val_kg: DirectedKG,
    val_queries: List[dict],
    test_kg: DirectedKG,
    test_queries: List[dict],
    scorer: SemanticScorer,
    has_pcst_fast: bool,
    device: str,
    max_test_queries: int,
    n_boot: int,
    out_dir: Path,
) -> Tuple[dict, dict, List[Tuple[QuerySubgraph, Set[int], Set[int]]]]:
    """Run equal-budget 9-point validation tuning + full test split evaluation."""
    base_cfg = DCQWConfig(
        omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5,
        beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.0,
        norm_degree=False, semantic_prior=0.25, query_gated=True,
    )

    val_items, val_considered = _collect_bfs_subgraphs(val_kg, val_queries, scorer, max_hops=4, max_nodes=300, limit=0)

    def _grid_eval(grid_params: List[dict], fn_factory: Callable[[dict, int, QuerySubgraph], np.ndarray]) -> Tuple[dict, List[dict]]:
        history = []
        best_p = grid_params[0]
        best_mrr = -1.0
        for p in grid_params:
            mrrs = [mrr_score(fn_factory(p, idx, sg), pos, exclude=sd) for idx, (sg, pos, sd) in enumerate(val_items)]
            mean_mrr = float(np.mean(mrrs)) if mrrs else 0.0
            history.append({**p, "val_mrr": mean_mrr})
            if mean_mrr > best_mrr:
                best_mrr = mean_mrr
                best_p = p
        return best_p, history

    # 1. Equal 9-point grids for base rankers (no boundary clamping)
    dcqw_grid = [{"eta_0": e, "beta": b} for e in (0.10, 0.20, 0.35) for b in (0.20, 0.35, 0.55)]
    best_dcqw, hist_dcqw = _grid_eval(
        dcqw_grid, lambda p, _i, sg: solve_resolvent_torch(sg, replace(base_cfg, **p), device=device)
    )

    ctrw_grid = [{"rate_scale": rs, "eta_0": e} for rs in (0.05, 0.15, 0.40) for e in (0.05, 0.15, 0.35)]
    best_ctrw, hist_ctrw = _grid_eval(
        ctrw_grid,
        lambda p, _i, sg: baseline_classical_ctrw(
            sg, replace(base_cfg, eta_0=p["eta_0"]), directed=False, normalize_rows=True, rate_scale=p["rate_scale"]
        ),
    )

    bidir_grid = [{"eta_0": e} for e in (0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95)]
    best_bidir, hist_bidir = _grid_eval(
        bidir_grid,
        lambda p, _i, sg: baseline_query_conditioned_ppr(sg, replace(base_cfg, eta_0=p["eta_0"]), directed=False),
    )

    pcst_grid = [{"edge_cost": ec} for ec in (0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.45, 0.60, 0.80)]
    best_pcst_cos, hist_pcst_cos = _grid_eval(
        pcst_grid, lambda p, _i, sg: baseline_pcst_cosine_tiebreak(sg, edge_cost=p["edge_cost"])
    )
    best_pcst_fast: Optional[dict] = None
    hist_pcst_fast: List[dict] = []
    if has_pcst_fast:
        best_pcst_fast, hist_pcst_fast = _grid_eval(
            pcst_grid,
            lambda p, _i, sg: baseline_pcst_fast(sg, edge_cost=p["edge_cost"], tie_scores=sg.node_align),
        )

    # 2. Precompute val walk distributions and tune walk-prized hybrids on identical 9-point grids
    cfg_dcqw = replace(base_cfg, **best_dcqw)
    cfg_ctrw = replace(base_cfg, eta_0=best_ctrw["eta_0"])
    cfg_bidir = replace(base_cfg, eta_0=best_bidir["eta_0"])

    val_dcqw_walks = [solve_resolvent_torch(sg, cfg_dcqw, device=device) for sg, _, _ in val_items]
    val_ctrw_walks = [
        baseline_classical_ctrw(sg, cfg_ctrw, directed=False, normalize_rows=True, rate_scale=best_ctrw["rate_scale"])
        for sg, _, _ in val_items
    ]
    val_bidir_walks = [baseline_query_conditioned_ppr(sg, cfg_bidir, directed=False) for sg, _, _ in val_items]

    hybrid_grid = [{"lam": lam, "edge_cost": ec} for lam in (0.25, 0.50, 0.75) for ec in (0.15, 0.25, 0.40)]
    best_hyb_dcqw, hist_hyb_dcqw = _grid_eval(
        hybrid_grid,
        lambda p, i, sg: baseline_walk_prized_pcst(
            sg, val_dcqw_walks[i], lam=p["lam"], edge_cost=p["edge_cost"], use_pcst_fast=has_pcst_fast
        ),
    )
    best_hyb_ctrw, hist_hyb_ctrw = _grid_eval(
        hybrid_grid,
        lambda p, i, sg: baseline_walk_prized_pcst(
            sg, val_ctrw_walks[i], lam=p["lam"], edge_cost=p["edge_cost"], use_pcst_fast=has_pcst_fast
        ),
    )
    best_hyb_ppr, hist_hyb_ppr = _grid_eval(
        hybrid_grid,
        lambda p, i, sg: baseline_walk_prized_pcst(
            sg, val_bidir_walks[i], lam=p["lam"], edge_cost=p["edge_cost"], use_pcst_fast=has_pcst_fast
        ),
    )

    # 3. Per-hop damping sensitivity sweep on CWQ validation split
    per_hop_sweep = []
    if dataset_name == "cwq" and val_items:
        for b in (0.0, 0.20, 0.35, 0.60):
            for d0 in (1, 2):
                for mu in (0.0, 0.15, 0.35):
                    cfg_s = replace(cfg_dcqw, beta=b, d_0=d0, mu_hub=mu)
                    buckets: Dict[str, Dict[str, List[float]]] = {
                        "1hop": {"r5": [], "mrr": []},
                        "2hop": {"r5": [], "mrr": []},
                        "3+hop": {"r5": [], "mrr": []},
                    }
                    for sg, pos, seeds in val_items:
                        min_hop = min(int(sg.seed_dist[a]) for a in pos)
                        hb = "1hop" if min_hop <= 1 else ("2hop" if min_hop == 2 else "3+hop")
                        sc = solve_resolvent_torch(sg, cfg_s, device=device)
                        buckets[hb]["r5"].append(recall_at_k(sc, pos, 5, exclude=seeds))
                        buckets[hb]["mrr"].append(mrr_score(sc, pos, exclude=seeds))
                    per_hop_sweep.append({
                        "beta": b,
                        "d_0": d0,
                        "mu_hub": mu,
                        **{
                            hb: {
                                "count": len(vals["mrr"]),
                                "r5": float(np.mean(vals["r5"])) if vals["r5"] else 0.0,
                                "mrr": float(np.mean(vals["mrr"])) if vals["mrr"] else 0.0,
                            }
                            for hb, vals in buckets.items()
                        },
                    })

    # 4. Full Test Evaluation using frozen val-tuned configs
    test_items, test_considered = _collect_bfs_subgraphs(
        test_kg, test_queries, scorer, max_hops=4, max_nodes=300, limit=max_test_queries
    )
    walk_cache: Dict[str, Dict[int, np.ndarray]] = {"dcqw": {}, "ctrw": {}, "ppr": {}}

    def _get_dcqw(idx: int, sg: QuerySubgraph) -> np.ndarray:
        if idx not in walk_cache["dcqw"]:
            walk_cache["dcqw"][idx] = solve_resolvent_torch(sg, cfg_dcqw, device=device)
        return walk_cache["dcqw"][idx]

    def _get_ctrw(idx: int, sg: QuerySubgraph) -> np.ndarray:
        if idx not in walk_cache["ctrw"]:
            walk_cache["ctrw"][idx] = baseline_classical_ctrw(
                sg, cfg_ctrw, directed=False, normalize_rows=True, rate_scale=best_ctrw["rate_scale"]
            )
        return walk_cache["ctrw"][idx]

    def _get_ppr(idx: int, sg: QuerySubgraph) -> np.ndarray:
        if idx not in walk_cache["ppr"]:
            walk_cache["ppr"][idx] = baseline_query_conditioned_ppr(sg, cfg_bidir, directed=False)
        return walk_cache["ppr"][idx]

    method_fns: Dict[str, Callable[[int, QuerySubgraph], np.ndarray]] = {
        "DCQW-Resolvent-GPU": _get_dcqw,
        "DCQW-Prized-PCST": lambda i, sg: baseline_walk_prized_pcst(
            sg, _get_dcqw(i, sg), lam=best_hyb_dcqw["lam"], edge_cost=best_hyb_dcqw["edge_cost"], use_pcst_fast=has_pcst_fast
        ),
        "CTRW-Prized-PCST": lambda i, sg: baseline_walk_prized_pcst(
            sg, _get_ctrw(i, sg), lam=best_hyb_ctrw["lam"], edge_cost=best_hyb_ctrw["edge_cost"], use_pcst_fast=has_pcst_fast
        ),
        "PPR-Bidir-Prized-PCST": lambda i, sg: baseline_walk_prized_pcst(
            sg, _get_ppr(i, sg), lam=best_hyb_ppr["lam"], edge_cost=best_hyb_ppr["edge_cost"], use_pcst_fast=has_pcst_fast
        ),
        "PCST-Proxy": lambda _i, sg: baseline_pcst_proxy(sg, edge_cost=0.25),
        "PCST-Cosine-TieBreak": lambda _i, sg: baseline_pcst_cosine_tiebreak(
            sg, edge_cost=best_pcst_cos["edge_cost"]
        ),
        **({
            "PCST-Fast-Exact": lambda _i, sg: baseline_pcst_fast(
                sg, edge_cost=best_pcst_fast["edge_cost"], tie_scores=sg.node_align
            )
        } if has_pcst_fast and best_pcst_fast is not None else {}),
        "Query-Cond-CTRW-Tuned": _get_ctrw,
        "Query-Cond-PPR-Bidir-Tuned": _get_ppr,
        "DCQW-NoReset": lambda _i, sg: baseline_dcqw_no_reset(sg, cfg_dcqw, device=device),
        "Blind-Damped-DCQW": lambda _i, sg: solve_resolvent_torch(sg, replace(cfg_dcqw, query_gated=False), device=device),
    }

    all_methods = list(method_fns.keys())
    hybrid_family = [
        m for m in ("PCST-Proxy", "PCST-Cosine-TieBreak", "PCST-Fast-Exact", "CTRW-Prized-PCST", "PPR-Bidir-Prized-PCST", "DCQW-Resolvent-GPU")
        if m in method_fns
    ]
    test_eval = _evaluate_method_records(
        items=test_items,
        method_fns=method_fns,
        total_considered=test_considered,
        primary_ref="DCQW-Resolvent-GPU",
        sig_families={
            "DCQW-Resolvent-GPU": [m for m in all_methods if m != "DCQW-Resolvent-GPU"],
            "DCQW-Prized-PCST": hybrid_family,
        },
        n_boot=n_boot,
        device=device,
    )

    tuned_params = {
        "has_pcst_fast": has_pcst_fast,
        "dcqw": best_dcqw,
        "ctrw": best_ctrw,
        "ppr_bidir": best_bidir,
        "pcst_cosine_tiebreak": best_pcst_cos,
        "pcst_fast_exact": best_pcst_fast,
        "dcqw_prized_pcst": best_hyb_dcqw,
        "ctrw_prized_pcst": best_hyb_ctrw,
        "ppr_bidir_prized_pcst": best_hyb_ppr,
    }
    tuning_grids = {
        "dcqw": hist_dcqw,
        "ctrw": hist_ctrw,
        "ppr_bidir": hist_bidir,
        "pcst_cosine_tiebreak": hist_pcst_cos,
        "pcst_fast_exact": hist_pcst_fast,
        "dcqw_prized_pcst": hist_hyb_dcqw,
        "ctrw_prized_pcst": hist_hyb_ctrw,
        "ppr_bidir_prized_pcst": hist_hyb_ppr,
    }

    out = {
        "dataset": dataset_name,
        "val_considered": val_considered,
        "val_evaluated": len(val_items),
        "tuned_params": tuned_params,
        "tuning_grids": tuning_grids,
        **({"per_hop_damping_sweep": per_hop_sweep} if per_hop_sweep else {}),
        "test": test_eval,
    }
    (out_dir / f"stage2_{dataset_name}_val_and_test.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out, tuned_params, test_items


def run_cwq_beam_caps(
    kg: DirectedKG,
    queries: List[dict],
    scorer: SemanticScorer,
    tuned_params: dict,
    caps: Sequence[int],
    has_pcst_fast: bool,
    device: str,
    max_test_queries: int,
    n_boot: int,
    out_dir: Path,
) -> dict:
    """Evaluate CWQ beam coverage scaling and hybrid controls across subgraph capacity caps."""
    base_cfg = DCQWConfig(
        omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5,
        beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.0,
        norm_degree=False, semantic_prior=0.25, query_gated=True,
    )
    cfg_dcqw = replace(base_cfg, **tuned_params["dcqw"])
    cfg_ctrw = replace(base_cfg, eta_0=tuned_params["ctrw"]["eta_0"])
    cfg_bidir = replace(base_cfg, eta_0=tuned_params["ppr_bidir"]["eta_0"])

    caps_sorted = sorted(int(c) for c in caps)
    max_cap = max(caps_sorted)
    per_cap_items: Dict[int, List[Tuple[QuerySubgraph, Set[int], Set[int]]]] = {c: [] for c in caps_sorted}

    considered = 0
    for item in queries:
        if max_test_queries > 0 and considered >= max_test_queries:
            break
        considered += 1
        seeds_map = {s: 1.0 for s in item["seeds"] if s in kg.node_to_idx}
        if not seeds_map:
            continue
        subg_max = extract_query_subgraph_beam(
            kg,
            seed_scores=seeds_map,
            max_hops=4,
            max_nodes=max_cap,
            include_reverse_in_bfs=True,
            node_aligner=_fast_lexical_aligner(item["question"]),
        )
        id_to_loc_max = {nid: i for i, nid in enumerate(subg_max.node_ids)}
        if not any(a in id_to_loc_max for a in item["answers"]):
            continue
        _score_subgraph_once(subg_max, item["question"], scorer)
        for c in caps_sorted:
            sg = _slice_subgraph_prefix(subg_max, c)
            id_to_loc = {nid: i for i, nid in enumerate(sg.node_ids)}
            pos = {id_to_loc[a] for a in item["answers"] if a in id_to_loc}
            if pos:
                seeds = set(np.nonzero(sg.seed_vec > 0)[0].tolist())
                per_cap_items[c].append((sg, pos, seeds))

    cap_results = {}
    for c in caps_sorted:
        walk_cache: Dict[str, Dict[int, np.ndarray]] = {"dcqw": {}, "ctrw": {}, "ppr": {}}

        def _get_dcqw(idx: int, sg: QuerySubgraph, _wc=walk_cache) -> np.ndarray:
            if idx not in _wc["dcqw"]:
                _wc["dcqw"][idx] = solve_resolvent_torch(sg, cfg_dcqw, device=device)
            return _wc["dcqw"][idx]

        def _get_ctrw(idx: int, sg: QuerySubgraph, _wc=walk_cache) -> np.ndarray:
            if idx not in _wc["ctrw"]:
                _wc["ctrw"][idx] = baseline_classical_ctrw(
                    sg, cfg_ctrw, directed=False, normalize_rows=True, rate_scale=tuned_params["ctrw"]["rate_scale"]
                )
            return _wc["ctrw"][idx]

        def _get_ppr(idx: int, sg: QuerySubgraph, _wc=walk_cache) -> np.ndarray:
            if idx not in _wc["ppr"]:
                _wc["ppr"][idx] = baseline_query_conditioned_ppr(sg, cfg_bidir, directed=False)
            return _wc["ppr"][idx]

        hyb_d = tuned_params["dcqw_prized_pcst"]
        hyb_c = tuned_params["ctrw_prized_pcst"]
        hyb_p = tuned_params["ppr_bidir_prized_pcst"]
        p_cos = tuned_params["pcst_cosine_tiebreak"]
        p_fast = tuned_params.get("pcst_fast_exact")

        method_fns: Dict[str, Callable[[int, QuerySubgraph], np.ndarray]] = {
            "DCQW-Resolvent-GPU": _get_dcqw,
            "DCQW-Prized-PCST": lambda i, sg, _d=hyb_d, _fn=_get_dcqw: baseline_walk_prized_pcst(
                sg, _fn(i, sg), lam=_d["lam"], edge_cost=_d["edge_cost"], use_pcst_fast=has_pcst_fast
            ),
            "CTRW-Prized-PCST": lambda i, sg, _c=hyb_c, _fn=_get_ctrw: baseline_walk_prized_pcst(
                sg, _fn(i, sg), lam=_c["lam"], edge_cost=_c["edge_cost"], use_pcst_fast=has_pcst_fast
            ),
            "PPR-Bidir-Prized-PCST": lambda i, sg, _p=hyb_p, _fn=_get_ppr: baseline_walk_prized_pcst(
                sg, _fn(i, sg), lam=_p["lam"], edge_cost=_p["edge_cost"], use_pcst_fast=has_pcst_fast
            ),
            "PCST-Cosine-TieBreak": lambda _i, sg, _pc=p_cos: baseline_pcst_cosine_tiebreak(
                sg, edge_cost=_pc["edge_cost"]
            ),
            **({
                "PCST-Fast-Exact": lambda _i, sg, _pf=p_fast: baseline_pcst_fast(
                    sg, edge_cost=_pf["edge_cost"], tie_scores=sg.node_align
                )
            } if has_pcst_fast and p_fast is not None else {}),
        }
        all_m = list(method_fns.keys())
        cap_results[str(c)] = _evaluate_method_records(
            items=per_cap_items[c],
            method_fns=method_fns,
            total_considered=considered,
            primary_ref="DCQW-Resolvent-GPU",
            sig_families={
                "DCQW-Resolvent-GPU": [m for m in all_m if m != "DCQW-Resolvent-GPU"],
                "DCQW-Prized-PCST": [m for m in all_m if m != "DCQW-Prized-PCST"],
            },
            n_boot=n_boot,
            device=device,
        )

    out = {"dataset": "cwq", "caps": cap_results}
    (out_dir / "stage2_cwq_beam_caps.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cwq-val-triples", type=Path, required=True)
    parser.add_argument("--cwq-val-queries", type=Path, required=True)
    parser.add_argument("--cwq-test-triples", type=Path, required=True)
    parser.add_argument("--cwq-test-queries", type=Path, required=True)
    parser.add_argument("--webqsp-val-triples", type=Path, required=True)
    parser.add_argument("--webqsp-val-queries", type=Path, required=True)
    parser.add_argument("--webqsp-test-triples", type=Path, required=True)
    parser.add_argument("--webqsp-test-queries", type=Path, required=True)
    parser.add_argument("--scorer", choices=["lexical", "dense"], default="dense")
    parser.add_argument("--model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--cache-embeddings", action="store_true")
    parser.add_argument("--check-bge-cache-queries", type=int, default=50)
    parser.add_argument("--sparse-audit-limit", type=int, default=100)
    parser.add_argument("--caps", type=int, nargs="+", default=[300, 600, 1000])
    parser.add_argument("--mcwf-limit", type=int, default=120)
    parser.add_argument("--mcwf-traj", type=int, default=512)
    parser.add_argument("--max-test-queries", type=int, default=0)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--skip-beam-caps", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eff_device = args.device
    if eff_device == "cuda":
        import torch

        if not torch.cuda.is_available():
            eff_device = "cpu"

    cwq_val_kg = load_tsv_kg(args.cwq_val_triples)
    cwq_val_q = load_jsonl_queries(args.cwq_val_queries)
    cwq_test_kg = load_tsv_kg(args.cwq_test_triples)
    cwq_test_q = load_jsonl_queries(args.cwq_test_queries)

    preflight_path = args.out_dir / "stage2_preflight.json"
    preflight = None
    if args.resume and preflight_path.exists():
        loaded_pre = json.loads(preflight_path.read_text(encoding="utf-8"))
        bge_chk = loaded_pre.get("bge_cache_equivalence", {})
        if args.scorer == "lexical" or bool(bge_chk.get("passed", False)):
            preflight = loaded_pre
            print(f"[Stage 2] Resumed preflight from {preflight_path.name}", flush=True)
    if preflight is None:
        print("[Stage 2] Running preflight...", flush=True)
        preflight = run_preflight(
            cwq_test_kg, cwq_test_q, args.scorer, args.model, eff_device, args.check_bge_cache_queries, args.out_dir
        )
        print(f"[Stage 2] Preflight saved (gpu={preflight['gpu_name']}, pcst_fast={preflight['has_pcst_fast']})", flush=True)
    has_pcst_fast = bool(preflight["has_pcst_fast"])

    scorer: SemanticScorer = (
        SentenceTransformerScorer(
            model_name=args.model, device=eff_device, cache_embeddings=args.cache_embeddings
        )
        if args.scorer == "dense"
        else LexicalTFIDFScorer()
    )

    sparse_path = args.out_dir / "stage2_sparse_audit.json"
    if args.resume and sparse_path.exists():
        sparse_audit = json.loads(sparse_path.read_text(encoding="utf-8"))
        print(f"[Stage 2] Resumed sparse audit from {sparse_path.name}", flush=True)
    else:
        print(f"[Stage 2] Running sparse solver parity audit (limit={args.sparse_audit_limit}, caps={args.caps})...", flush=True)
        sparse_audit = run_sparse_solver_audit(
            cwq_test_kg, cwq_test_q, scorer, args.caps, args.sparse_audit_limit, eff_device, args.out_dir
        )
        print(f"[Stage 2] Sparse audit saved (evaluated={sparse_audit['evaluated_queries']})", flush=True)

    cwq_path = args.out_dir / "stage2_cwq_val_and_test.json"
    mcwf_path = args.out_dir / "stage2_mcwf_audit.json"
    cwq_test_items = None
    if args.resume and cwq_path.exists():
        cwq_res = json.loads(cwq_path.read_text(encoding="utf-8"))
        cwq_tuned = cwq_res["tuned_params"]
        print(f"[Stage 2] Resumed CWQ val+test from {cwq_path.name}", flush=True)
    else:
        print("[Stage 2] Running CWQ val tuning, per-hop sweep & full test...", flush=True)
        cwq_res, cwq_tuned, cwq_test_items = run_val_tuning_and_full_test(
            "cwq",
            cwq_val_kg,
            cwq_val_q,
            cwq_test_kg,
            cwq_test_q,
            scorer,
            has_pcst_fast,
            eff_device,
            args.max_test_queries,
            args.n_boot,
            args.out_dir,
        )
        print(f"[Stage 2] CWQ val+test saved (evaluated={cwq_res['test']['evaluated_queries']}/{cwq_res['test']['total_queries']})", flush=True)

    if args.resume and mcwf_path.exists():
        mcwf_audit = json.loads(mcwf_path.read_text(encoding="utf-8"))
        print(f"[Stage 2] Resumed MCWF audit from {mcwf_path.name}", flush=True)
    else:
        target_mcwf = max(1, args.mcwf_limit)
        if cwq_test_items is None:
            mcwf_subgs: List[Tuple[QuerySubgraph, Set[int], Set[int]]] = []
            for idx_q, item in enumerate(cwq_test_q):
                if args.max_test_queries > 0 and idx_q >= args.max_test_queries:
                    break
                if len(mcwf_subgs) >= target_mcwf:
                    break
                seeds_map = {s: 1.0 for s in item["seeds"] if s in cwq_test_kg.node_to_idx}
                if not seeds_map:
                    continue
                sg = extract_query_subgraph(
                    cwq_test_kg, seed_scores=seeds_map, max_hops=4, max_nodes=300, include_reverse_in_bfs=True
                )
                id_to_loc = {nid: i for i, nid in enumerate(sg.node_ids)}
                pos: Set[int] = {id_to_loc[a] for a in item["answers"] if a in id_to_loc}
                if not pos:
                    continue
                _score_subgraph_once(sg, item["question"], scorer)
                mcwf_subgs.append((sg, pos, set(np.nonzero(sg.seed_vec > 0)[0].tolist())))
        else:
            mcwf_subgs = cwq_test_items[:target_mcwf]
        print(f"[Stage 2] Running MCWF omega>0 audit (limit={len(mcwf_subgs)}, traj={args.mcwf_traj})...", flush=True)
        mcwf_audit = run_mcwf_audit(mcwf_subgs, args.mcwf_traj, eff_device, args.out_dir)
        print("[Stage 2] MCWF audit saved.", flush=True)

    webqsp_path = args.out_dir / "stage2_webqsp_val_and_test.json"
    if args.resume and webqsp_path.exists():
        webqsp_res = json.loads(webqsp_path.read_text(encoding="utf-8"))
        print(f"[Stage 2] Resumed WebQSP val+test from {webqsp_path.name}", flush=True)
    else:
        print("[Stage 2] Loading WebQSP KGs & running val tuning + full test...", flush=True)
        webqsp_val_kg = load_tsv_kg(args.webqsp_val_triples)
        webqsp_val_q = load_jsonl_queries(args.webqsp_val_queries)
        webqsp_test_kg = load_tsv_kg(args.webqsp_test_triples)
        webqsp_test_q = load_jsonl_queries(args.webqsp_test_queries)

        webqsp_res, _, _ = run_val_tuning_and_full_test(
            "webqsp",
            webqsp_val_kg,
            webqsp_val_q,
            webqsp_test_kg,
            webqsp_test_q,
            scorer,
            has_pcst_fast,
            eff_device,
            args.max_test_queries,
            args.n_boot,
            args.out_dir,
        )
        print(f"[Stage 2] WebQSP val+test saved (evaluated={webqsp_res['test']['evaluated_queries']}/{webqsp_res['test']['total_queries']})", flush=True)

    beam_caps = {}
    beam_path = args.out_dir / "stage2_cwq_beam_caps.json"
    if not args.skip_beam_caps:
        if args.resume and beam_path.exists():
            beam_caps = json.loads(beam_path.read_text(encoding="utf-8"))
            print(f"[Stage 2] Resumed CWQ beam caps from {beam_path.name}", flush=True)
        else:
            print(f"[Stage 2] Running CWQ beam coverage scaling caps={args.caps}...", flush=True)
            beam_caps = run_cwq_beam_caps(
                cwq_test_kg,
                cwq_test_q,
                scorer,
                cwq_tuned,
                args.caps,
                has_pcst_fast,
                eff_device,
                args.max_test_queries,
                args.n_boot,
                args.out_dir,
            )
            print("[Stage 2] CWQ beam caps saved.", flush=True)

    print("STAGE2_RUNNER_COMPLETE", json.dumps({
        "has_pcst_fast": has_pcst_fast,
        "sparse_evaluated": sparse_audit["evaluated_queries"],
        "mcwf_evaluated": mcwf_audit["evaluated_queries"],
        "cwq_test_evaluated": cwq_res["test"]["evaluated_queries"],
        "webqsp_test_evaluated": webqsp_res["test"]["evaluated_queries"],
        "beam_caps_keys": list(beam_caps.get("caps", {}).keys()),
    }))


if __name__ == "__main__":
    main()
