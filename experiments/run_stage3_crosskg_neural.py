"""Stage 3 Runner: Non-Freebase Cross-KG Transfer (2Wiki/MuSiQue) & Supervised Neural Baselines."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import torch

from dcqw_rag.baselines import (
    baseline_classical_ctrw,
    baseline_cosine_similarity,
    baseline_pcst_cosine_tiebreak,
    baseline_pcst_fast,
    baseline_query_conditioned_ppr,
    baseline_walk_prized_pcst,
)
from dcqw_rag.encoders import LexicalTFIDFScorer, SemanticScorer, SentenceTransformerScorer
from dcqw_rag.graph import QuerySubgraph
from dcqw_rag.neural_baselines import (
    QueryConditionedGAT,
    SubgraphRAGDDERetriever,
    score_neural_retriever,
    train_neural_retriever,
)
from dcqw_rag.operators import DCQWConfig
from dcqw_rag.solvers import solve_resolvent_torch
from experiments.kaggle_runner import load_jsonl_queries, load_tsv_kg
from experiments.run_stage2_retrieval import _collect_bfs_subgraphs, _evaluate_method_records

DEFAULT_CWQ_TUNED = {
    "dcqw": {"eta_0": 0.20, "beta": 0.35},
    "ctrw": {"rate_scale": 0.15, "eta_0": 0.05},
    "ppr_bidir": {"eta_0": 0.95},
    "pcst_cosine_tiebreak": {"edge_cost": 0.25},
    "pcst_fast_exact": {"edge_cost": 0.80},
    "dcqw_prized_pcst": {"lam": 0.75, "edge_cost": 0.40},
    "ctrw_prized_pcst": {"lam": 0.75, "edge_cost": 0.40},
    "ppr_bidir_prized_pcst": {"lam": 0.75, "edge_cost": 0.40},
}


def _evaluate_dataset_stage3(
    tag: str,
    triples_path: Path,
    queries_path: Path,
    scorer: SemanticScorer,
    tuned: dict,
    dde_model: torch.nn.Module,
    gat_model: torch.nn.Module,
    has_pcst_fast: bool,
    device: str,
    max_test_queries: int,
    n_boot: int,
    out_path: Path,
    resume: bool,
) -> dict:
    if resume and out_path.exists():
        print(f"[Stage 3] Resumed {tag} from {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    print(f"[Stage 3] Evaluating {tag} ({queries_path.name})...", flush=True)
    kg = load_tsv_kg(triples_path)
    queries = load_jsonl_queries(queries_path)
    items, total_considered = _collect_bfs_subgraphs(
        kg, queries, scorer, max_hops=4, max_nodes=300, limit=max_test_queries
    )

    base_cfg = DCQWConfig(
        omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5,
        beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.0,
        norm_degree=False, semantic_prior=0.25, query_gated=True,
    )
    cfg_dcqw = replace(base_cfg, **tuned["dcqw"])
    cfg_nogate = replace(cfg_dcqw, query_gated=False)
    cfg_ctrw = replace(base_cfg, eta_0=tuned["ctrw"]["eta_0"])
    cfg_bidir = replace(base_cfg, eta_0=tuned["ppr_bidir"]["eta_0"])

    walk_cache: Dict[str, Dict[int, np.ndarray]] = {"dcqw": {}, "ctrw": {}, "ppr": {}}

    def _get_dcqw(i: int, sg: QuerySubgraph) -> np.ndarray:
        if i not in walk_cache["dcqw"]:
            walk_cache["dcqw"][i] = solve_resolvent_torch(sg, cfg_dcqw, device=device)
        return walk_cache["dcqw"][i]

    def _get_ctrw(i: int, sg: QuerySubgraph) -> np.ndarray:
        if i not in walk_cache["ctrw"]:
            walk_cache["ctrw"][i] = baseline_classical_ctrw(
                sg, cfg_ctrw, directed=False, normalize_rows=True, rate_scale=tuned["ctrw"]["rate_scale"]
            )
        return walk_cache["ctrw"][i]

    def _get_ppr(i: int, sg: QuerySubgraph) -> np.ndarray:
        if i not in walk_cache["ppr"]:
            walk_cache["ppr"][i] = baseline_query_conditioned_ppr(sg, cfg_bidir, directed=False)
        return walk_cache["ppr"][i]

    p_cos = tuned["pcst_cosine_tiebreak"]
    p_fast = tuned.get("pcst_fast_exact") or {"edge_cost": 0.80}
    h_dcqw = tuned["dcqw_prized_pcst"]
    h_ctrw = tuned["ctrw_prized_pcst"]
    h_ppr = tuned["ppr_bidir_prized_pcst"]

    method_fns: Dict[str, Callable[[int, QuerySubgraph], np.ndarray]] = {
        "DCQW-Resolvent-GPU": _get_dcqw,
        "DCQW-NoGate": lambda _i, sg: solve_resolvent_torch(sg, cfg_nogate, device=device),
        "DCQW-Prized-PCST": lambda i, sg: baseline_walk_prized_pcst(
            sg, _get_dcqw(i, sg), lam=h_dcqw["lam"], edge_cost=h_dcqw["edge_cost"], use_pcst_fast=has_pcst_fast
        ),
        "CTRW-Prized-PCST": lambda i, sg: baseline_walk_prized_pcst(
            sg, _get_ctrw(i, sg), lam=h_ctrw["lam"], edge_cost=h_ctrw["edge_cost"], use_pcst_fast=has_pcst_fast
        ),
        "PPR-Bidir-Prized-PCST": lambda i, sg: baseline_walk_prized_pcst(
            sg, _get_ppr(i, sg), lam=h_ppr["lam"], edge_cost=h_ppr["edge_cost"], use_pcst_fast=has_pcst_fast
        ),
        "PCST-Cosine-TieBreak": lambda _i, sg: baseline_pcst_cosine_tiebreak(sg, edge_cost=p_cos["edge_cost"]),
        **({
            "PCST-Fast-Exact": lambda _i, sg: baseline_pcst_fast(
                sg, edge_cost=p_fast["edge_cost"], tie_scores=sg.node_align
            )
        } if has_pcst_fast else {}),
        "Query-Cond-CTRW-Tuned": _get_ctrw,
        "Query-Cond-PPR-Bidir-Tuned": _get_ppr,
        "Plain-Cosine": lambda _i, sg: baseline_cosine_similarity(sg),
        "SubgraphRAG-DDE-Supervised": lambda _i, sg: score_neural_retriever(dde_model, sg, device=device),
        "InHouse-QGAT-Supervised": lambda _i, sg: score_neural_retriever(gat_model, sg, device=device),
    }

    all_m = list(method_fns.keys())
    eval_res = _evaluate_method_records(
        items=items,
        method_fns=method_fns,
        total_considered=total_considered,
        primary_ref="DCQW-Resolvent-GPU",
        sig_families={
            "DCQW-Resolvent-GPU": [m for m in all_m if m != "DCQW-Resolvent-GPU"],
            "DCQW-Prized-PCST": [m for m in all_m if m != "DCQW-Prized-PCST"],
        },
        n_boot=n_boot,
        device=device,
    )
    out = {
        "benchmark": tag,
        "protocol": "cwq_train_val_in_domain" if tag == "cwq" else "cwq_tuned_zero_shot_transfer",
        "cwq_tuned_params": tuned,
        **eval_res,
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Stage 3] {tag} saved (evaluated={eval_res['evaluated_queries']}/{eval_res['total_queries']})", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cwq-train-triples", type=Path, required=True)
    parser.add_argument("--cwq-train-queries", type=Path, required=True)
    parser.add_argument("--cwq-val-triples", type=Path, required=True)
    parser.add_argument("--cwq-val-queries", type=Path, required=True)
    parser.add_argument("--cwq-test-triples", type=Path, required=True)
    parser.add_argument("--cwq-test-queries", type=Path, required=True)
    parser.add_argument("--webqsp-test-triples", type=Path, required=True)
    parser.add_argument("--webqsp-test-queries", type=Path, required=True)
    parser.add_argument("--twowiki-triples", type=Path, required=True)
    parser.add_argument("--twowiki-queries", type=Path, required=True)
    parser.add_argument("--musique-triples", type=Path, required=True)
    parser.add_argument("--musique-queries", type=Path, required=True)
    parser.add_argument("--stage2-cwq-json", type=Path, default=None)
    parser.add_argument("--scorer", choices=["lexical", "dense"], default="dense")
    parser.add_argument("--model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--cache-embeddings", action="store_true")
    parser.add_argument("--train-limit", type=int, default=2500)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--max-test-queries", type=int, default=0)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eff_device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    try:
        import pcst_fast  # noqa: F401

        has_pcst_fast = True
    except ImportError:
        has_pcst_fast = False

    tuned = dict(DEFAULT_CWQ_TUNED)
    if args.stage2_cwq_json is not None and args.stage2_cwq_json.exists():
        loaded_s2 = json.loads(args.stage2_cwq_json.read_text(encoding="utf-8"))
        if "tuned_params" in loaded_s2:
            tuned.update(loaded_s2["tuned_params"])
            print(f"[Stage 3] Loaded Stage 2 CWQ tuned params from {args.stage2_cwq_json}", flush=True)

    scorer: SemanticScorer = (
        SentenceTransformerScorer(
            model_name=args.model, device=eff_device, cache_embeddings=args.cache_embeddings
        )
        if args.scorer == "dense"
        else LexicalTFIDFScorer()
    )

    train_meta_path = args.out_dir / "stage3_neural_training.json"
    dde_ckpt = args.out_dir / "subgraphrag_dde.pt"
    gat_ckpt = args.out_dir / "inhouse_qgat.pt"

    if args.resume and train_meta_path.exists() and dde_ckpt.exists() and gat_ckpt.exists():
        train_meta = json.loads(train_meta_path.read_text(encoding="utf-8"))
        dde_hid = int(train_meta["subgraphrag_dde"]["best_config"]["hidden_dim"])
        gat_hid = int(train_meta["inhouse_qgat"]["best_config"]["hidden_dim"])
        dde_model = SubgraphRAGDDERetriever(hidden_dim=dde_hid)
        gat_model = QueryConditionedGAT(hidden_dim=gat_hid)
        dde_model.load_state_dict(torch.load(dde_ckpt, map_location=eff_device, weights_only=True))
        gat_model.load_state_dict(torch.load(gat_ckpt, map_location=eff_device, weights_only=True))
        dde_model.to(eff_device).eval()
        gat_model.to(eff_device).eval()
        print("[Stage 3] Resumed SubgraphRAG-DDE and InHouse-QGAT checkpoints from disk.", flush=True)
    else:
        print(f"[Stage 3] Collecting CWQ train (limit={args.train_limit}) & val-500 for supervised training...", flush=True)
        tr_kg = load_tsv_kg(args.cwq_train_triples)
        tr_q = load_jsonl_queries(args.cwq_train_queries, limit=args.train_limit if args.train_limit > 0 else None)
        va_kg = load_tsv_kg(args.cwq_val_triples)
        va_q = load_jsonl_queries(args.cwq_val_queries)
        tr_items, _ = _collect_bfs_subgraphs(tr_kg, tr_q, scorer, max_hops=4, max_nodes=300, limit=0)
        va_items, _ = _collect_bfs_subgraphs(va_kg, va_q, scorer, max_hops=4, max_nodes=300, limit=0)

        print(f"[Stage 3] Training SubgraphRAG-DDE (train={len(tr_items)}, val={len(va_items)})...", flush=True)
        dde_model, dde_rep = train_neural_retriever(
            "subgraphrag_dde", tr_items, va_items, device=eff_device, epochs=args.epochs, seed=42
        )
        print(f"  [SubgraphRAG-DDE] best_cfg={dde_rep['best_config']} val_MRR={dde_rep['best_val_mrr']:.4f}", flush=True)

        print(f"[Stage 3] Training InHouse-QGAT (train={len(tr_items)}, val={len(va_items)})...", flush=True)
        gat_model, gat_rep = train_neural_retriever(
            "inhouse_qgat", tr_items, va_items, device=eff_device, epochs=args.epochs, seed=42
        )
        print(f"  [InHouse-QGAT] best_cfg={gat_rep['best_config']} val_MRR={gat_rep['best_val_mrr']:.4f}", flush=True)

        torch.save(dde_model.state_dict(), dde_ckpt)
        torch.save(gat_model.state_dict(), gat_ckpt)
        train_meta = {"subgraphrag_dde": dde_rep, "inhouse_qgat": gat_rep}
        train_meta_path.write_text(json.dumps(train_meta, indent=2), encoding="utf-8")

    benchmarks = [
        ("cwq", args.cwq_test_triples, args.cwq_test_queries, args.out_dir / "stage3_cwq_neural_vs_dcqw.json"),
        ("webqsp", args.webqsp_test_triples, args.webqsp_test_queries, args.out_dir / "stage3_webqsp_transfer.json"),
        ("2wiki", args.twowiki_triples, args.twowiki_queries, args.out_dir / "stage3_2wiki_transfer.json"),
        ("musique", args.musique_triples, args.musique_queries, args.out_dir / "stage3_musique_transfer.json"),
    ]
    res_map = {}
    for tag, t_path, q_path, out_p in benchmarks:
        res_map[tag] = _evaluate_dataset_stage3(
            tag=tag,
            triples_path=t_path,
            queries_path=q_path,
            scorer=scorer,
            tuned=tuned,
            dde_model=dde_model,
            gat_model=gat_model,
            has_pcst_fast=has_pcst_fast,
            device=eff_device,
            max_test_queries=args.max_test_queries,
            n_boot=args.n_boot,
            out_path=out_p,
            resume=args.resume,
        )

    print("STAGE3_RUNNER_COMPLETE", json.dumps({
        "has_pcst_fast": has_pcst_fast,
        "evaluated": {k: v["evaluated_queries"] for k, v in res_map.items()},
    }), flush=True)


if __name__ == "__main__":
    main()
