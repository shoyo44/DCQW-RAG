"""Full-Split Path-Guided Downstream LLM QA Evaluator (Single-Backend, Chat-Templated, Full Controls).

Evaluates Closed-Book, Plain-Cosine, Oracle-Path, DCQW-Resolvent-GPU, DCQW-Prized-PCST,
CTRW-Prized-PCST, PPR-Bidir-Prized-PCST, PCST-Cosine-TieBreak, Query-Cond-CTRW-Tuned,
Query-Cond-PPR-Bidir, and PCST-Proxy (plus optional pcst_fast) on a single backend
(`transformers` FP16 or `vllm` FP16) with separated Strict EM, Hit@1, Token F1,
Holm-Bonferroni significance tests, and disjoint E1-E4 error taxonomy.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import string
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from dcqw_rag.baselines import (
    baseline_classical_ctrw,
    baseline_pcst_cosine_tiebreak,
    baseline_pcst_fast,
    baseline_pcst_proxy,
    baseline_query_conditioned_ppr,
    baseline_walk_prized_pcst,
)
from dcqw_rag.encoders import LexicalTFIDFScorer, SemanticScorer, SentenceTransformerScorer
from dcqw_rag.graph import DirectedKG, extract_query_subgraph
from dcqw_rag.metrics import mrr_score, paired_bootstrap_test
from dcqw_rag.operators import DCQWConfig

DEFAULT_STAGE2_CWQ_TUNED = {
    "dcqw": {"eta_0": 0.20, "beta": 0.35},
    "ctrw": {"rate_scale": 0.15, "eta_0": 0.05},
    "ppr_bidir": {"eta_0": 0.95},
    "pcst_cosine_tiebreak": {"edge_cost": 0.25},
    "pcst_fast_exact": {"edge_cost": 0.80},
    "dcqw_prized_pcst": {"lam": 0.75, "edge_cost": 0.40},
    "ctrw_prized_pcst": {"lam": 0.75, "edge_cost": 0.40},
    "ppr_bidir_prized_pcst": {"lam": 0.75, "edge_cost": 0.40},
}

DEFAULT_STAGE2_WEBQSP_TUNED = {
    "dcqw": {"eta_0": 0.20, "beta": 0.55},
    "ctrw": {"rate_scale": 0.05, "eta_0": 0.35},
    "ppr_bidir": {"eta_0": 0.95},
    "pcst_cosine_tiebreak": {"edge_cost": 0.20},
    "pcst_fast_exact": {"edge_cost": 0.80},
    "dcqw_prized_pcst": {"lam": 0.50, "edge_cost": 0.40},
    "ctrw_prized_pcst": {"lam": 0.75, "edge_cost": 0.40},
    "ppr_bidir_prized_pcst": {"lam": 0.75, "edge_cost": 0.40},
}
from dcqw_rag.rag_pipeline import (
    build_flat_cosine_context,
    build_oracle_path_context,
    build_path_guided_context,
)
from dcqw_rag.solvers import solve_resolvent_torch
from experiments.kaggle_runner import load_jsonl_queries, load_tsv_kg


def _normalize_answer(text: str) -> str:
    text = text.lower().replace("_", " ")
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def strict_em(pred: str, golds: Sequence[str]) -> float:
    """Exact normalized match against any multi-alias gold answer string."""
    np_pred = _normalize_answer(pred)
    if not np_pred:
        return 0.0
    norm_golds = {_normalize_answer(g) for g in golds if _normalize_answer(g)}
    return 1.0 if np_pred in norm_golds else 0.0


def hit_at_1(pred: str, golds: Sequence[str]) -> float:
    """Substring normalized match check (Hit@1) across multi-alias gold strings."""
    np_pred = _normalize_answer(pred)
    if not np_pred:
        return 0.0
    return 1.0 if any(_normalize_answer(g) in np_pred and _normalize_answer(g) != "" for g in golds) else 0.0


def token_f1(pred: str, golds: Sequence[str]) -> float:
    p_toks = _normalize_answer(pred).split()
    if not p_toks:
        return 0.0
    best = 0.0
    for g in golds:
        g_toks = _normalize_answer(g).split()
        if not g_toks:
            continue
        common = sum((Counter(p_toks) & Counter(g_toks)).values())
        if common == 0:
            continue
        prec = common / len(p_toks)
        rec = common / len(g_toks)
        best = max(best, 2.0 * prec * rec / (prec + rec))
    return best


def _gold_in_context(context: str, golds: Sequence[str]) -> bool:
    norm_ctx = _normalize_answer(context)
    if not norm_ctx:
        return False
    return any(_normalize_answer(g) in norm_ctx and _normalize_answer(g) != "" for g in golds)


def _format_chat_prompt(tok, question: str, context: Optional[str]) -> str:
    if context is None:
        sys_msg = "Answer the question concisely. Output ONLY the short answer entity name with no explanation."
        user_msg = f"Question: {question}"
    else:
        sys_msg = (
            "Answer using ONLY the provided knowledge graph paths or triples. "
            "Output ONLY the short answer entity name with no explanation."
        )
        user_msg = f"{context}\n\nQuestion: {question}"

    if getattr(tok, "chat_template", None):
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{sys_msg}\n\n{user_msg}\nAnswer:"


def prepare_contexts(
    kg: DirectedKG,
    queries: List[dict],
    scorer: SemanticScorer,
    ctrw_rate_scale: float = 0.15,
    ctrw_eta0: float = 0.05,
    device: str = "cuda",
    lam_hybrid: float = 0.75,
    pcst_edge_cost: float = 0.25,
    include_pcst_fast: bool = False,
    tuned_params: Optional[dict] = None,
) -> Tuple[List[dict], List[dict]]:
    """Build path-guided, flat-cosine, and oracle contexts for in-subgraph queries + track E1/E2 reasons."""
    base_cfg = DCQWConfig(
        omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5,
        beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.0,
        norm_degree=False, semantic_prior=0.25, query_gated=True,
    )
    tp = tuned_params or {}
    cfg_res = replace(base_cfg, **tp["dcqw"]) if "dcqw" in tp else base_cfg
    cfg_ctrw = replace(base_cfg, eta_0=float(tp["ctrw"]["eta_0"])) if "ctrw" in tp else replace(base_cfg, eta_0=ctrw_eta0)
    eff_rate_scale = float(tp["ctrw"]["rate_scale"]) if "ctrw" in tp else ctrw_rate_scale
    cfg_bidir = replace(base_cfg, eta_0=float(tp["ppr_bidir"]["eta_0"])) if "ppr_bidir" in tp else base_cfg

    ec_cos = float(tp["pcst_cosine_tiebreak"]["edge_cost"]) if "pcst_cosine_tiebreak" in tp else pcst_edge_cost
    pfast_dict = tp.get("pcst_fast_exact")
    ec_fast = float(pfast_dict["edge_cost"]) if isinstance(pfast_dict, dict) else 0.80
    hyb_d = tp.get("dcqw_prized_pcst", {"lam": lam_hybrid, "edge_cost": pcst_edge_cost})
    hyb_c = tp.get("ctrw_prized_pcst", {"lam": lam_hybrid, "edge_cost": pcst_edge_cost})
    hyb_p = tp.get("ppr_bidir_prized_pcst", {"lam": lam_hybrid, "edge_cost": pcst_edge_cost})

    in_subg_items: List[dict] = []
    empty_items: List[dict] = []

    has_pcst_fast = False
    if include_pcst_fast:
        try:
            import pcst_fast  # noqa: F401
            has_pcst_fast = True
        except ImportError:
            has_pcst_fast = False

    for q_idx, item in enumerate(queries):
        if (q_idx + 1) % 250 == 0:
            print(f"  [prepare_contexts] processed {q_idx + 1}/{len(queries)} queries (in_subg={len(in_subg_items)})", flush=True)
        seeds_map = {s: 1.0 for s in item["seeds"] if s in kg.node_to_idx}
        if not seeds_map:
            empty_items.append({
                "question": item["question"],
                "answers": item["answers"],
                "empty_reason": "E1_entity_linking_miss",
            })
            continue
        subg = extract_query_subgraph(kg, seeds_map, max_hops=4, max_nodes=300, include_reverse_in_bfs=True)
        id_to_loc = {nid: i for i, nid in enumerate(subg.node_ids)}
        positives: Set[int] = {id_to_loc[a] for a in item["answers"] if a in id_to_loc}
        if not positives:
            empty_items.append({
                "question": item["question"],
                "answers": item["answers"],
                "empty_reason": "E2_subgraph_miss",
            })
            continue

        edge_triples = [(subg.node_ids[e.u], e.rel, subg.node_ids[e.v]) for e in subg.edges]
        node_align, edge_scores = scorer.score_edges_and_nodes(item["question"], subg.node_ids, edge_triples)
        subg.node_align = np.array([node_align[nid] for nid in subg.node_ids], dtype=np.float64)
        for e in subg.edges:
            e.fwd_score, e.bwd_score = edge_scores[(subg.node_ids[e.u], e.rel, subg.node_ids[e.v])]

        seeds_set = set(np.nonzero(subg.seed_vec > 0)[0].tolist())
        min_hop = min(int(subg.seed_dist[a]) for a in positives)

        sc_dcqw = solve_resolvent_torch(subg, cfg_res, device=device)
        sc_bidir = baseline_query_conditioned_ppr(subg, cfg_bidir, directed=False)
        sc_ctrw = baseline_classical_ctrw(
            subg, cfg_ctrw, directed=False, normalize_rows=True, rate_scale=eff_rate_scale
        )
        sc_dcqw_pcst = baseline_walk_prized_pcst(
            subg, sc_dcqw, lam=float(hyb_d["lam"]), edge_cost=float(hyb_d["edge_cost"]), use_pcst_fast=has_pcst_fast
        )
        sc_pcst_cos = baseline_pcst_cosine_tiebreak(subg, edge_cost=ec_cos)

        scores_map = {
            "DCQW-Resolvent-GPU": sc_dcqw,
            "DCQW-Prized-PCST": sc_dcqw_pcst,
            "CTRW-Prized-PCST": baseline_walk_prized_pcst(
                subg, sc_ctrw, lam=float(hyb_c["lam"]), edge_cost=float(hyb_c["edge_cost"]), use_pcst_fast=has_pcst_fast
            ),
            "PPR-Bidir-Prized-PCST": baseline_walk_prized_pcst(
                subg, sc_bidir, lam=float(hyb_p["lam"]), edge_cost=float(hyb_p["edge_cost"]), use_pcst_fast=has_pcst_fast
            ),
            "PCST-Cosine-TieBreak": sc_pcst_cos,
            "Query-Cond-PPR-Bidir-Tuned": sc_bidir,
            "Query-Cond-CTRW-Tuned": sc_ctrw,
            "PCST-Proxy": baseline_pcst_proxy(subg, edge_cost=0.25),
        }
        if has_pcst_fast:
            scores_map["PCST-Fast-Exact"] = baseline_pcst_fast(subg, edge_cost=ec_fast, tie_scores=subg.node_align)

        contexts = {
            m: build_path_guided_context(subg, sc, top_k_nodes=12, max_triples=24)
            for m, sc in scores_map.items()
        }
        contexts["Plain-Cosine"] = build_flat_cosine_context(subg, max_triples=24)
        contexts["Oracle-Path"] = build_oracle_path_context(subg, positives, max_triples=24)
        in_subg_items.append({
            "question": item["question"],
            "answers": item["answers"],
            "min_hop": int(min_hop),
            "mrr_dcqw": float(mrr_score(sc_dcqw, positives, exclude=seeds_set)),
            "mrr_dcqw_pcst": float(mrr_score(sc_dcqw_pcst, positives, exclude=seeds_set)),
            "mrr_ppr": float(mrr_score(sc_bidir, positives, exclude=seeds_set)),
            "mrr_pcst_cos": float(mrr_score(sc_pcst_cos, positives, exclude=seeds_set)),
            "contexts": contexts,
        })

    return in_subg_items, empty_items


def _load_transformers_llm(model_candidates: List[str]):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    last_err = None
    for mid in model_candidates:
        try:
            tok = AutoTokenizer.from_pretrained(mid)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"
            mdl = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float16, device_map="auto")
            mdl.eval()
            return mid, tok, mdl
        except Exception as exc:
            last_err = f"{mid}: {exc}"
    raise RuntimeError(f"All LLM candidates failed: {last_err}")


def _load_vllm_engine(model_candidates: List[str], tensor_parallel_size: int = 1):
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM

    tp = min(int(tensor_parallel_size), max(1, torch.cuda.device_count()))
    last_err = None
    for mid in model_candidates:
        try:
            tok = AutoTokenizer.from_pretrained(mid)
            llm = LLM(
                model=mid,
                dtype="half",
                kv_cache_dtype="float16",
                max_model_len=2048,
                tensor_parallel_size=tp,
                gpu_memory_utilization=0.85,
                trust_remote_code=False,
            )
            return mid, tok, llm
        except Exception as exc:
            last_err = f"{mid}: {exc}"
    raise RuntimeError(f"All vLLM candidates failed: {last_err}")


def _batched_generate_transformers(
    tok,
    mdl,
    prompts: List[str],
    batch_size: int = 16,
    max_new_tokens: int = 48,
) -> List[str]:
    import torch

    eos_ids = [tok.eos_token_id] if tok.eos_token_id is not None else []
    for stop_tok in ("<|eot_id|>", "<|end_of_text|>"):
        tid = tok.convert_tokens_to_ids(stop_tok)
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)

    outputs: List[str] = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(mdl.device)
        with torch.no_grad():
            gen = mdl.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_ids if eos_ids else None,
            )
        for j in range(len(batch)):
            prompt_len = enc["input_ids"].shape[1]
            text = tok.decode(gen[j, prompt_len:], skip_special_tokens=True).strip()
            outputs.append(text.splitlines()[0].strip() if text else "")
    return outputs


def _generate_vllm(llm, prompts: List[str], max_new_tokens: int = 48) -> List[str]:
    from vllm import SamplingParams

    params = SamplingParams(
        temperature=0.0,
        max_tokens=max_new_tokens,
        stop=["<|eot_id|>", "<|end_of_text|>", "\n"],
    )
    outs = llm.generate(prompts, params)
    return [o.outputs[0].text.strip() if o.outputs else "" for o in outs]


def _holm_bonferroni_adjust(raw_pvals: Dict[str, dict]) -> Dict[str, dict]:
    """Attach Holm-Bonferroni adjusted p-values across the pre-specified test family."""
    items = sorted(raw_pvals.items(), key=lambda kv: kv[1]["p"])
    m = len(items)
    running_max = 0.0
    adjusted: Dict[str, dict] = {}
    for rank, (name, st) in enumerate(items):
        p_h = min(1.0, max(running_max, float(st["p"]) * float(m - rank)))
        running_max = p_h
        adjusted[name] = {**st, "p_holm": p_h}
    return adjusted


def _extract_deterministic_case_studies(
    in_items: Sequence[dict],
    per_arm_preds: Dict[str, List[str]],
    per_arm_hits: Dict[str, List[float]],
    seed: int = 42,
) -> dict:
    """Auto-extract non-cherry-picked case studies using Section 3.7 deterministic rules."""
    arm_show = [
        k for k in (
            "Closed-Book", "Plain-Cosine", "DCQW-Resolvent-GPU", "DCQW-Prized-PCST",
            "CTRW-Prized-PCST", "PCST-Cosine-TieBreak", "Query-Cond-PPR-Bidir-Tuned", "Oracle-Path",
        )
        if k in per_arm_preds
    ]

    def _pack(idx: int) -> dict:
        it = in_items[idx]
        ctxs = it.get("contexts", {})
        return {
            "query_idx": idx,
            "question": it["question"],
            "answers": it["answers"],
            "min_hop": it.get("min_hop"),
            "predictions": {a: per_arm_preds[a][idx] for a in arm_show},
            "hits": {a: float(per_arm_hits[a][idx]) for a in arm_show},
            "dcqw_pcst_context_head": ctxs.get("DCQW-Prized-PCST", "").splitlines()[:5],
            "ppr_bidir_context_head": ctxs.get("Query-Cond-PPR-Bidir-Tuned", "").splitlines()[:5],
        }

    primary = "DCQW-Prized-PCST" if "DCQW-Prized-PCST" in per_arm_hits else next(iter(per_arm_hits))
    gains: List[Tuple[float, int]] = []
    if "Query-Cond-PPR-Bidir-Tuned" in per_arm_hits:
        for i in range(len(in_items)):
            if per_arm_hits[primary][i] >= 1.0 and per_arm_hits["Query-Cond-PPR-Bidir-Tuned"][i] < 1.0:
                gap = float(in_items[i].get("mrr_dcqw_pcst", 0.0)) - float(in_items[i].get("mrr_ppr", 0.0))
                gains.append((gap, i))
        gains.sort(key=lambda t: t[0], reverse=True)

    losses: List[Tuple[float, int]] = []
    comp_pcst = "PCST-Cosine-TieBreak" if "PCST-Cosine-TieBreak" in per_arm_hits else None
    if comp_pcst is not None:
        for i in range(len(in_items)):
            if per_arm_hits[primary][i] < 1.0 and per_arm_hits[comp_pcst][i] >= 1.0:
                gap = float(in_items[i].get("mrr_pcst_cos", 0.0)) - float(in_items[i].get("mrr_dcqw_pcst", 0.0))
                losses.append((gap, i))
        losses.sort(key=lambda t: t[0], reverse=True)

    multihop_idxs = [i for i, it in enumerate(in_items) if int(it.get("min_hop") or 0) >= 2]
    rng = np.random.default_rng(seed)
    sampled_mh: List[int] = []
    if multihop_idxs:
        chosen = rng.choice(multihop_idxs, size=min(5, len(multihop_idxs)), replace=False)
        sampled_mh = [int(x) for x in chosen]

    return {
        "largest_gain_vs_ppr": [_pack(i) for _, i in gains[:3]],
        "largest_loss_vs_pcst": [_pack(i) for _, i in losses[:3]],
        "fixed_seed_multihop_sample": [_pack(i) for i in sampled_mh],
    }


def _compute_sig_family(
    ref_key: str,
    summary_keys: Sequence[str],
    per_q_hit: Dict[str, List[float]],
    per_q_em: Dict[str, List[float]],
) -> Tuple[List[str], dict, dict]:
    family = [k for k in summary_keys if k not in (ref_key, "Oracle-Path")]
    raw_hit_sig, raw_em_sig = {}, {}
    ref_hit = np.asarray(per_q_hit[ref_key], dtype=np.float64)
    ref_em = np.asarray(per_q_em[ref_key], dtype=np.float64)
    for comp in family:
        dh, loh, hih, ph = paired_bootstrap_test(ref_hit, np.asarray(per_q_hit[comp], dtype=np.float64), seed=42)
        de, loe, hie, pe = paired_bootstrap_test(ref_em, np.asarray(per_q_em[comp], dtype=np.float64), seed=42)
        raw_hit_sig[comp] = {"delta_hit1": dh, "ci95": [loh, hih], "p": ph}
        raw_em_sig[comp] = {"delta_strict_em": de, "ci95": [loe, hie], "p": pe}
    return family, _holm_bonferroni_adjust(raw_hit_sig), _holm_bonferroni_adjust(raw_em_sig)


def evaluate_llm_on_datasets(
    model_candidates: List[str],
    datasets: Dict[str, Tuple[List[dict], List[dict]]],
    backend: str = "transformers",
    batch_size: int = 16,
    max_new_tokens: int = 48,
    tensor_parallel_size: int = 1,
    primary_ref: str = "DCQW-Prized-PCST",
    arms_filter: Optional[Sequence[str]] = None,
) -> dict:
    """Run single-backend chat-templated LLM evaluation across all arms and controls."""
    import torch

    t_start = time.perf_counter()
    if backend == "vllm":
        used_model, tok, engine = _load_vllm_engine(model_candidates, tensor_parallel_size=tensor_parallel_size)
        gen_fn = lambda pr: _generate_vllm(engine, pr, max_new_tokens=max_new_tokens)
    else:
        used_model, tok, engine = _load_transformers_llm(model_candidates)
        gen_fn = lambda pr: _batched_generate_transformers(
            tok, engine, pr, batch_size=batch_size, max_new_tokens=max_new_tokens
        )
    print(f"[Stage 4] Loaded {used_model} on backend={backend} in {time.perf_counter() - t_start:.1f}s", flush=True)

    out = {"model": used_model, "backend": backend, "primary_ref": primary_ref, "datasets": {}}

    for ds_name, (in_items, empty_items) in datasets.items():
        if not in_items:
            out["datasets"][ds_name] = {
                "summary": {}, "significance_hit1": {}, "significance_strict_em": {}, "case_studies": {}
            }
            continue
        available_arms = list(in_items[0]["contexts"].keys())
        if arms_filter:
            available_arms = [a for a in available_arms if a in set(arms_filter)]

        e1_count = sum(1 for it in empty_items if it.get("empty_reason") == "E1_entity_linking_miss")
        e2_count = len(empty_items) - e1_count

        # Compute Closed-Book predictions ONCE for empty items + in-subgraph items
        cb_empty_prompts = [_format_chat_prompt(tok, it["question"], None) for it in empty_items]
        cb_empty_preds = gen_fn(cb_empty_prompts) if cb_empty_prompts else []
        cb_empty_em = [strict_em(p, it["answers"]) for p, it in zip(cb_empty_preds, empty_items)]
        cb_empty_hit = [hit_at_1(p, it["answers"]) for p, it in zip(cb_empty_preds, empty_items)]
        cb_empty_f1 = [token_f1(p, it["answers"]) for p, it in zip(cb_empty_preds, empty_items)]

        cb_in_prompts = [_format_chat_prompt(tok, it["question"], None) for it in in_items]
        cb_in_preds = gen_fn(cb_in_prompts) if cb_in_prompts else []
        cb_in_em = [strict_em(p, it["answers"]) for p, it in zip(cb_in_preds, in_items)]
        cb_in_hit = [hit_at_1(p, it["answers"]) for p, it in zip(cb_in_preds, in_items)]
        cb_in_f1 = [token_f1(p, it["answers"]) for p, it in zip(cb_in_preds, in_items)]

        summary: Dict[str, dict] = {
            "Closed-Book": {
                "in_subg_count": len(in_items),
                "total_count": len(in_items) + len(empty_items),
                "strict_em": float(np.mean(cb_in_em)),
                "hit1": float(np.mean(cb_in_hit)),
                "token_f1": float(np.mean(cb_in_f1)),
                "avg_tokens": 0.0,
                "all_query_strict_em_with_fallback": float(np.mean(cb_in_em + cb_empty_em)),
                "all_query_hit1_with_fallback": float(np.mean(cb_in_hit + cb_empty_hit)),
                "all_query_f1_with_fallback": float(np.mean(cb_in_f1 + cb_empty_f1)),
                "error_taxonomy": {"E1_missing_seeds": e1_count, "E2_subgraph_miss": e2_count},
            }
        }
        per_q_preds: Dict[str, List[str]] = {"Closed-Book": cb_in_preds}
        per_q_em: Dict[str, List[float]] = {"Closed-Book": cb_in_em}
        per_q_hit: Dict[str, List[float]] = {"Closed-Book": cb_in_hit}

        for arm_idx, m in enumerate(available_arms, start=1):
            t_arm = time.perf_counter()
            prompts = [_format_chat_prompt(tok, it["question"], it["contexts"][m]) for it in in_items]
            preds = gen_fn(prompts)
            ems = [strict_em(p, it["answers"]) for p, it in zip(preds, in_items)]
            hits = [hit_at_1(p, it["answers"]) for p, it in zip(preds, in_items)]
            f1s = [token_f1(p, it["answers"]) for p, it in zip(preds, in_items)]
            tok_lens = [len(tok.encode(it["contexts"][m])) for it in in_items]

            # Disjoint E1-E4 error taxonomy based on Hit@1 across all queries (sums strictly to total errors)
            e3_cutoff = 0
            e4_reader = 0
            for it, h in zip(in_items, hits):
                if h < 1.0:
                    if _gold_in_context(it["contexts"][m], it["answers"]):
                        e4_reader += 1
                    else:
                        e3_cutoff += 1
            e1_wrong = sum(
                1 for it, h in zip(empty_items, cb_empty_hit)
                if h < 1.0 and it.get("empty_reason") == "E1_entity_linking_miss"
            )
            e2_wrong = sum(
                1 for it, h in zip(empty_items, cb_empty_hit)
                if h < 1.0 and it.get("empty_reason") == "E2_subgraph_miss"
            )

            mean_em = float(np.mean(ems))
            mean_hit = float(np.mean(hits))
            mean_toks = float(np.mean(tok_lens))
            per_q_preds[m] = preds
            per_q_em[m] = ems
            per_q_hit[m] = hits
            summary[m] = {
                "in_subg_count": len(in_items),
                "total_count": len(in_items) + len(empty_items),
                "strict_em": mean_em,
                "hit1": mean_hit,
                "token_f1": float(np.mean(f1s)),
                "avg_tokens": mean_toks,
                "hit1_per_1k_tokens": mean_hit / max(1e-6, mean_toks / 1000.0),
                "all_query_strict_em_with_fallback": float(np.mean(ems + cb_empty_em)),
                "all_query_hit1_with_fallback": float(np.mean(hits + cb_empty_hit)),
                "all_query_f1_with_fallback": float(np.mean(f1s + cb_empty_f1)),
                "error_taxonomy_hit1": {
                    "E1_entity_linking_miss": e1_wrong,
                    "E2_subgraph_miss": e2_wrong,
                    "E3_context_cutoff": e3_cutoff,
                    "E4_reader_failure": e4_reader,
                    "total_errors_hit1": e1_wrong + e2_wrong + e3_cutoff + e4_reader,
                },
            }
            print(
                f"  [{ds_name}] ({arm_idx}/{len(available_arms)}) {m:<26} EM={mean_em:.3f} Hit@1={mean_hit:.3f} F1={float(np.mean(f1s)):.3f} ({time.perf_counter() - t_arm:.1f}s)",
                flush=True,
            )

        ref_key = primary_ref if primary_ref in per_q_hit else available_arms[0]
        family, sig_hit1, sig_em = _compute_sig_family(ref_key, list(summary.keys()), per_q_hit, per_q_em)
        sig_res = {}
        if "DCQW-Resolvent-GPU" in per_q_hit:
            _, res_hit1, res_em = _compute_sig_family("DCQW-Resolvent-GPU", list(summary.keys()), per_q_hit, per_q_em)
            sig_res = {"hit1": res_hit1, "strict_em": res_em}

        out["datasets"][ds_name] = {
            "ref_arm": ref_key,
            "holm_family": family,
            "summary": summary,
            "significance_hit1": sig_hit1,
            "significance_strict_em": sig_em,
            "significance_vs_dcqw_resolvent": sig_res,
            "case_studies": _extract_deterministic_case_studies(in_items, per_q_preds, per_q_hit),
        }

    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _load_stage2_tuned(path: Optional[Path], default_map: dict) -> dict:
    if path is not None and path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if "tuned_params" in data:
            return data["tuned_params"]
    return dict(default_map)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cwq-triples", type=Path, required=True)
    parser.add_argument("--cwq-queries", type=Path, required=True)
    parser.add_argument("--webqsp-triples", type=Path, required=True)
    parser.add_argument("--webqsp-queries", type=Path, required=True)
    parser.add_argument("--cwq-stage2-json", type=Path, default=None)
    parser.add_argument("--webqsp-stage2-json", type=Path, default=None)
    parser.add_argument("--llm-candidates", type=str, nargs="+", default=["Qwen/Qwen2.5-7B-Instruct"])
    parser.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--scorer", choices=["lexical", "dense"], default="dense")
    parser.add_argument("--embed-model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--cache-embeddings", action="store_true")
    parser.add_argument("--include-pcst-fast", action="store_true")
    parser.add_argument("--primary-ref", type=str, default="DCQW-Prized-PCST")
    parser.add_argument("--arms", type=str, nargs="*", default=None)
    parser.add_argument("--save-contexts", type=Path, default=None)
    parser.add_argument("--load-contexts", type=Path, default=None)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if not args.prepare_only and args.out is None:
        parser.error("--out is required unless --prepare-only is set")

    if args.resume and not args.prepare_only and args.out is not None and args.out.exists():
        print(f"[Stage 4] Resumed existing output {args.out}", flush=True)
        return

    if args.resume and args.prepare_only and args.save_contexts is not None and args.save_contexts.exists():
        print(f"[Stage 4] Resumed existing contexts {args.save_contexts}", flush=True)
        print("CONTEXTS_PREPARED")
        return

    if args.load_contexts and args.load_contexts.exists():
        print(f"[Stage 4] Loading precomputed contexts from {args.load_contexts}...", flush=True)
        loaded = json.loads(args.load_contexts.read_text(encoding="utf-8"))
        datasets = {k: (v["in_items"], v["empty_items"]) for k, v in loaded.items()}
    else:
        lim = None if args.limit <= 0 else args.limit
        cwq_tuned = _load_stage2_tuned(args.cwq_stage2_json, DEFAULT_STAGE2_CWQ_TUNED)
        webqsp_tuned = _load_stage2_tuned(args.webqsp_stage2_json, DEFAULT_STAGE2_WEBQSP_TUNED)

        cwq_kg = load_tsv_kg(args.cwq_triples)
        cwq_q = load_jsonl_queries(args.cwq_queries, limit=lim)
        webqsp_kg = load_tsv_kg(args.webqsp_triples)
        webqsp_q = load_jsonl_queries(args.webqsp_queries, limit=lim)

        scorer: SemanticScorer = (
            SentenceTransformerScorer(
                model_name=args.embed_model,
                device=args.device,
                cache_embeddings=args.cache_embeddings,
            )
            if args.scorer == "dense"
            else LexicalTFIDFScorer()
        )
        print(f"[Stage 4] Preparing CWQ contexts ({len(cwq_q)} queries)...", flush=True)
        cwq_in, cwq_empty = prepare_contexts(
            cwq_kg, cwq_q, scorer, device=args.device, include_pcst_fast=args.include_pcst_fast, tuned_params=cwq_tuned
        )
        print(f"[Stage 4] Preparing WebQSP contexts ({len(webqsp_q)} queries)...", flush=True)
        webqsp_in, webqsp_empty = prepare_contexts(
            webqsp_kg, webqsp_q, scorer, device=args.device, include_pcst_fast=args.include_pcst_fast, tuned_params=webqsp_tuned
        )
        del scorer
        gc.collect()
        datasets = {"cwq": (cwq_in, cwq_empty), "webqsp": (webqsp_in, webqsp_empty)}
        if args.save_contexts:
            args.save_contexts.parent.mkdir(parents=True, exist_ok=True)
            args.save_contexts.write_text(
                json.dumps({k: {"in_items": v[0], "empty_items": v[1]} for k, v in datasets.items()}),
                encoding="utf-8",
            )
            print(f"[Stage 4] Saved contexts to {args.save_contexts}", flush=True)

    if args.prepare_only:
        print("CONTEXTS_PREPARED")
        return

    res = evaluate_llm_on_datasets(
        args.llm_candidates,
        datasets,
        backend=args.backend,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        tensor_parallel_size=args.tensor_parallel_size,
        primary_ref=args.primary_ref,
        arms_filter=args.arms,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("LLM_QA_DONE")


if __name__ == "__main__":
    main()
