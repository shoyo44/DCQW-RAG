"""Phase 3: End-to-End Graph RAG LLM QA Evaluator (EM, Token F1, and Accuracy per 1k Tokens).

Evaluates DCQW-Resolvent vs. Classical PPR and PCST-Proxy with both `compressed` and
`raw_triples` context serialization across OpenAI / Azure / NVIDIA NIM / vLLM endpoints.

Usage:
  set LLM_API_KEY=your_key
  python experiments/run_rag_llm_eval.py --triples data/cwq/kb.tsv --queries data/cwq/eval_test.jsonl --limit 100
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import string
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np

from dcqw_rag.baselines import baseline_pcst_proxy, baseline_ppr
from dcqw_rag.encoders import LexicalTFIDFScorer, SemanticScorer, SentenceTransformerScorer
from dcqw_rag.graph import extract_query_subgraph
from dcqw_rag.metrics import mrr_score, ndcg_at_k, recall_at_k
from dcqw_rag.operators import DCQWConfig
from dcqw_rag.rag_pipeline import build_compressed_context, query_openai_compatible_llm
from dcqw_rag.solvers import solve_krylov_resolvent, solve_mc_trajectories
from experiments.kaggle_runner import load_jsonl_queries, load_tsv_kg


def _normalize_answer(text: str) -> str:
    text = text.lower().replace("_", " ")
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(pred: str, golds: List[str]) -> float:
    np_pred = _normalize_answer(pred)
    return 1.0 if any(_normalize_answer(g) in np_pred or np_pred == _normalize_answer(g) for g in golds) else 0.0


def token_f1(pred: str, golds: List[str]) -> float:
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
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--scorer", choices=["lexical", "dense"], default="dense")
    parser.add_argument("--embed-model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--backend", choices=["api", "hf"], default="hf")
    parser.add_argument("--hf-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--llm-model", type=str, default="meta/llama-3.1-8b-instruct")
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--mode", choices=["compressed", "raw_triples"], default="compressed")
    parser.add_argument("--eval-hybrid", action="store_true", help="Also log omega=0.22 MC hybrid retrieval on evaluated queries.")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--out", type=Path, default=Path("results/rag_llm_eval.json"))
    args = parser.parse_args()

    kg = load_tsv_kg(args.triples)
    queries = load_jsonl_queries(args.queries, limit=args.limit)
    if args.scorer == "dense":
        scorer: SemanticScorer = SentenceTransformerScorer(model_name=args.embed_model)
    else:
        lex = LexicalTFIDFScorer().fit([q["question"] for q in queries] + kg.idx_to_node)
        scorer = lex

    cfg = DCQWConfig(omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5, beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.0, semantic_prior=0.25)
    cfg_mc = DCQWConfig(omega=0.22, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5, beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.25, semantic_prior=0.25)
    methods = ("DCQW-Resolvent", "Classical-PPR-Sym", "PCST-Proxy")
    prepared: List[dict] = []
    hybrid_ret: Dict[str, List[float]] = {"r5": [], "mrr": [], "ndcg5": []}

    for q_idx, item in enumerate(queries):
        seeds_map = {s: 1.0 for s in item["seeds"] if s in kg.node_to_idx}
        if not seeds_map:
            continue
        subg = extract_query_subgraph(kg, seeds_map, max_hops=4, max_nodes=300, include_reverse_in_bfs=True)
        edge_triples = [(subg.node_ids[e.u], e.rel, subg.node_ids[e.v]) for e in subg.edges]
        node_align, edge_scores = scorer.score_edges_and_nodes(item["question"], subg.node_ids, edge_triples)
        subg.node_align = np.array([node_align[nid] for nid in subg.node_ids], dtype=np.float64)
        for e in subg.edges:
            e.fwd_score, e.bwd_score = edge_scores[(subg.node_ids[e.u], e.rel, subg.node_ids[e.v])]

        id_to_loc = {nid: i for i, nid in enumerate(subg.node_ids)}
        positives = {id_to_loc[a] for a in item["answers"] if a in id_to_loc}
        if not positives:
            continue

        if args.eval_hybrid:
            seeds = set(np.nonzero(subg.seed_vec > 0)[0].tolist())
            mc_scores = solve_mc_trajectories(subg, cfg_mc, n_trajectories=96, seed=42 + q_idx)
            hybrid_ret["r5"].append(recall_at_k(mc_scores, positives, k=5, exclude=seeds))
            hybrid_ret["mrr"].append(mrr_score(mc_scores, positives, exclude=seeds))
            hybrid_ret["ndcg5"].append(ndcg_at_k(mc_scores, positives, k=5, exclude=seeds))

        scores_map = {
            "DCQW-Resolvent": solve_krylov_resolvent(subg, cfg),
            "Classical-PPR-Sym": baseline_ppr(subg, alpha=0.20 / 1.20, directed=False),
            "PCST-Proxy": baseline_pcst_proxy(subg),
        }
        contexts = {name: build_compressed_context(subg, sc, mode=args.mode) for name, sc in scores_map.items()}
        prepared.append({"question": item["question"], "answers": item["answers"], "contexts": contexts})

    # Free embedder before loading LLM on GPU
    del scorer
    gc.collect()
    if args.backend == "hf":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        tok = AutoTokenizer.from_pretrained(args.hf_model)
        llm = AutoModelForCausalLM.from_pretrained(args.hf_model, torch_dtype=torch.float16, device_map="auto")
        llm.eval()

        def _ask_llm(question: str, context: str) -> str:
            prompt = (
                "Answer the question concisely with just the entity name(s) using ONLY the provided directed knowledge graph paths.\n\n"
                f"{context}\n\nQuestion: {question}\nAnswer:"
            )
            messages = [{"role": "user", "content": prompt}]
            text_in = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tok(text_in, return_tensors="pt").to(llm.device)
            with torch.no_grad():
                out = llm.generate(**inputs, max_new_tokens=48, do_sample=False)
            gen_ids = out[0][inputs["input_ids"].shape[1] :]
            return tok.decode(gen_ids, skip_special_tokens=True).strip()
    else:
        def _ask_llm(question: str, context: str) -> str:
            return query_openai_compatible_llm(question, context, model=args.llm_model, base_url=args.base_url)

    stats: Dict[str, Dict[str, List[float]]] = {m: {"em": [], "f1": [], "tokens": []} for m in methods}
    for row in prepared:
        for name in methods:
            ctx = row["contexts"][name]
            approx_toks = max(1.0, len(ctx.split()) * 1.33)
            ans = _ask_llm(row["question"], ctx)
            stats[name]["em"].append(exact_match(ans, row["answers"]))
            stats[name]["f1"].append(token_f1(ans, row["answers"]))
            stats[name]["tokens"].append(approx_toks)

    summary: dict = {"evaluated_queries": len(prepared), "llm_model": args.hf_model if args.backend == "hf" else args.llm_model, "methods": {}}
    for m, vals in stats.items():
        mean_em = float(np.mean(vals["em"])) if vals["em"] else 0.0
        mean_f1 = float(np.mean(vals["f1"])) if vals["f1"] else 0.0
        mean_tok = float(np.mean(vals["tokens"])) if vals["tokens"] else 1.0
        summary["methods"][m] = {
            "em": mean_em,
            "token_f1": mean_f1,
            "avg_context_tokens": mean_tok,
            "em_per_1k_tokens": 1000.0 * mean_em / mean_tok,
        }
    if hybrid_ret["mrr"]:
        summary["dcqw_mc_hybrid_omega022"] = {k: float(np.mean(v)) for k, v in hybrid_ret.items()}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
