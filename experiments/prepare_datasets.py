"""Dataset preparation utilities for MetaQA (1/2/3-hop), WebQSP, CWQ, and HotpotQA."""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path
from typing import Dict, List


METAQA_KB_URL = "https://raw.githubusercontent.com/yuyuz/MetaQA/master/data/kb.txt"
METAQA_QA_URLS = {
    "1hop": "https://raw.githubusercontent.com/yuyuz/MetaQA/master/data/1-hop/vanilla/qa_test.txt",
    "2hop": "https://raw.githubusercontent.com/yuyuz/MetaQA/master/data/2-hop/vanilla/qa_test.txt",
    "3hop": "https://raw.githubusercontent.com/yuyuz/MetaQA/master/data/3-hop/vanilla/qa_test.txt",
}


def _parse_metaqa_qa(raw_path: Path, out_jsonl: Path, limit: int | None = None) -> int:
    count = 0
    with raw_path.open("r", encoding="utf-8") as fin, out_jsonl.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line or "\t" not in line:
                continue
            q_raw, ans_raw = line.split("\t", 1)
            seeds = re.findall(r"\[([^\]]+)\]", q_raw)
            question = re.sub(r"[\[\]]", "", q_raw).strip()
            answers = [a.strip() for a in ans_raw.split("|") if a.strip()]
            if not seeds or not answers:
                continue
            fout.write(json.dumps({"question": question, "seeds": seeds, "answers": answers}) + "\n")
            count += 1
            if limit is not None and count >= limit:
                break
    return count


def prepare_metaqa(out_dir: Path, local_dir: Path | None = None, limit: int | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    kb_src = (local_dir / "kb.txt") if local_dir else (raw_dir / "kb.txt")
    if not kb_src.exists():
        print(f"Downloading MetaQA KB from {METAQA_KB_URL} ...")
        urllib.request.urlretrieve(METAQA_KB_URL, kb_src)

    # Convert pipe-delimited MetaQA KB (head|rel|tail) to TSV (head\trel\ttail)
    kb_tsv = out_dir / "kb.tsv"
    n_edges = 0
    with kb_src.open("r", encoding="utf-8") as fin, kb_tsv.open("w", encoding="utf-8") as fout:
        for line in fin:
            parts = line.strip().split("|")
            if len(parts) == 3:
                fout.write(f"{parts[0]}\t{parts[1]}\t{parts[2]}\n")
                n_edges += 1
    print(f"Wrote {n_edges} directed triples to {kb_tsv}")

    for hop, url in METAQA_QA_URLS.items():
        qa_src = (local_dir / f"{hop}_qa_test.txt") if local_dir else (raw_dir / f"{hop}_qa_test.txt")
        if not qa_src.exists():
            print(f"Downloading MetaQA {hop} test set ...")
            urllib.request.urlretrieve(url, qa_src)
        out_jsonl = out_dir / f"eval_{hop}.jsonl"
        n_q = _parse_metaqa_qa(qa_src, out_jsonl, limit=limit)
        print(f"Wrote {n_q} queries to {out_jsonl}")


def prepare_hf_kgqa(
    dataset_name: str,
    out_dir: Path,
    split: str = "test",
    limit: int | None = 1000,
    exclude_questions: set[str] | None = None,
    append_kb: bool = False,
    out_jsonl_name: str | None = None,
) -> List[str]:
    """Normalize HuggingFace KGQA datasets (`RoG-webqsp` / `RoG-cwq`) to TSV + JSONL."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Install HuggingFace `datasets` (`pip install datasets`) to download WebQSP/CWQ.") from exc

    repo_map: Dict[str, str] = {
        "webqsp": "rmanluo/RoG-webqsp",
        "cwq": "rmanluo/RoG-cwq",
    }
    if dataset_name not in repo_map:
        raise ValueError(f"Unsupported HF KGQA dataset: {dataset_name}")

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(repo_map[dataset_name], split=split)
    kb_tsv = out_dir / "kb.tsv"
    eval_jsonl = out_dir / (out_jsonl_name or f"eval_{split}.jsonl")

    seen_edges = set()
    if append_kb and kb_tsv.exists():
        with kb_tsv.open("r", encoding="utf-8") as fk:
            for line in fk:
                parts = line.rstrip("\n").split("\t")
                if len(parts) == 3:
                    seen_edges.add((parts[0], parts[1], parts[2]))

    written_questions: List[str] = []
    kb_mode = "a" if (append_kb and kb_tsv.exists()) else "w"
    with kb_tsv.open(kb_mode, encoding="utf-8") as f_kb, eval_jsonl.open("w", encoding="utf-8") as f_q:
        for row in ds:
            if limit is not None and len(written_questions) >= limit:
                break
            q = row["question"]
            if exclude_questions and q in exclude_questions:
                continue
            seeds = row.get("q_entity", [])
            answers = row.get("a_entity", [])
            if not seeds or not answers:
                continue
            for h, r, t in row.get("graph", []):
                edge = (h, r, t)
                if edge not in seen_edges:
                    seen_edges.add(edge)
                    f_kb.write(f"{h}\t{r}\t{t}\n")
            f_q.write(json.dumps({"question": q, "seeds": seeds, "answers": answers}) + "\n")
            written_questions.append(q)

    print(f"Prepared {dataset_name} ({split}): {len(seen_edges)} triples -> {kb_tsv}, {len(written_questions)} queries -> {eval_jsonl}")
    return written_questions


def prepare_leakage_free_val_500(
    dataset_name: str,
    out_dir: Path,
    val_size: int = 500,
    write_train_kb: bool = False,
) -> None:
    """Create a 500-query validation split (and optional non-overlapping train split)."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Install HuggingFace `datasets` to build val splits.") from exc

    repo_map = {"webqsp": "rmanluo/RoG-webqsp", "cwq": "rmanluo/RoG-cwq"}
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_val = load_dataset(repo_map[dataset_name], split="validation")

    kb_val_tsv = out_dir / "kb_val.tsv"
    val_jsonl = out_dir / "eval_val_500.jsonl"
    borrowed_path = out_dir / "borrowed_train_ids.json"

    val_rows = []
    for row in ds_val:
        if len(val_rows) >= val_size:
            break
        if row.get("q_entity") and row.get("a_entity"):
            val_rows.append(row)

    borrowed_train_indices: List[int] = []
    ds_train = None
    if len(val_rows) < val_size or write_train_kb:
        ds_train = load_dataset(repo_map[dataset_name], split="train")
        if len(val_rows) < val_size:
            # WebQSP only has 246 official validation rows; deterministically borrow remaining rows from train
            for idx, row in enumerate(ds_train):
                if len(val_rows) >= val_size:
                    break
                if row.get("q_entity") and row.get("a_entity"):
                    val_rows.append(row)
                    borrowed_train_indices.append(idx)

    seen_val_edges = set()
    with kb_val_tsv.open("w", encoding="utf-8") as f_kb_val, val_jsonl.open("w", encoding="utf-8") as f_v:
        for row in val_rows:
            for h, r, t in row.get("graph", []):
                edge = (h, r, t)
                if edge not in seen_val_edges:
                    seen_val_edges.add(edge)
                    f_kb_val.write(f"{h}\t{r}\t{t}\n")
            f_v.write(json.dumps({"question": row["question"], "seeds": row["q_entity"], "answers": row["a_entity"]}) + "\n")

    n_train = 0
    if write_train_kb and ds_train is not None:
        kb_tsv = out_dir / "kb.tsv"
        train_jsonl = out_dir / "train_excluding_val.jsonl"
        borrowed_set = set(borrowed_train_indices)
        seen_hashes = {hash(e) for e in seen_val_edges}
        with kb_tsv.open("w", encoding="utf-8") as f_kb, train_jsonl.open("w", encoding="utf-8") as f_t:
            for h, r, t in seen_val_edges:
                f_kb.write(f"{h}\t{r}\t{t}\n")
            for idx, row in enumerate(ds_train):
                if idx in borrowed_set or not row.get("q_entity") or not row.get("a_entity"):
                    continue
                for h, r, t in row.get("graph", []):
                    eh = hash((h, r, t))
                    if eh not in seen_hashes:
                        seen_hashes.add(eh)
                        f_kb.write(f"{h}\t{r}\t{t}\n")
                f_t.write(json.dumps({"question": row["question"], "seeds": row["q_entity"], "answers": row["a_entity"]}) + "\n")
                n_train += 1

    borrowed_path.write_text(json.dumps({
        "dataset": dataset_name,
        "val_count": len(val_rows),
        "val_edges_count": len(seen_val_edges),
        "borrowed_from_train_count": len(borrowed_train_indices),
        "borrowed_train_indices": borrowed_train_indices,
        "remaining_train_count": n_train if write_train_kb else None,
    }, indent=2), encoding="utf-8")
    print(
        f"Prepared leakage-free {dataset_name}: val={len(val_rows)} (borrowed={len(borrowed_train_indices)}), val_edges={len(seen_val_edges)}, write_train_kb={write_train_kb}",
        flush=True,
    )


def prepare_cwq_train_slice(out_dir: Path, limit: int = 2500) -> None:
    """Prepare a memory-safe training slice from RoG-cwq train split (zero val/test overlap)."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Install HuggingFace `datasets` to build CWQ train slice.") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    ds_train = load_dataset("rmanluo/RoG-cwq", split="train")
    kb_tsv = out_dir / "kb_train.tsv"
    train_jsonl = out_dir / "train_slice.jsonl"

    seen_edges = set()
    n_q = 0
    with kb_tsv.open("w", encoding="utf-8") as f_kb, train_jsonl.open("w", encoding="utf-8") as f_q:
        for row in ds_train:
            if limit > 0 and n_q >= limit:
                break
            if not row.get("q_entity") or not row.get("a_entity"):
                continue
            for h, r, t in row.get("graph", []):
                edge = (h, r, t)
                if edge not in seen_edges:
                    seen_edges.add(edge)
                    f_kb.write(f"{h}\t{r}\t{t}\n")
            f_q.write(json.dumps({"question": row["question"], "seeds": row["q_entity"], "answers": row["a_entity"]}) + "\n")
            n_q += 1
    print(f"Prepared CWQ train slice: {len(seen_edges)} triples -> {kb_tsv}, {n_q} queries -> {train_jsonl}", flush=True)


def _extract_row_paragraphs(row: dict) -> List[tuple[str, List[str]]]:
    """Normalize paragraph/sentence structures across 2WikiMultihopQA and MuSiQue mirrors."""
    ctx = row.get("context", {})
    pairs: List[tuple[str, List[str]]] = []
    if isinstance(ctx, dict) and "title" in ctx:
        sents_list = ctx.get("sentences") or ctx.get("content") or []
        for t, sents in zip(ctx["title"], sents_list):
            t_clean = str(t).strip()
            if t_clean:
                s_list = [str(s).strip() for s in sents] if isinstance(sents, (list, tuple)) else [str(sents).strip()]
                pairs.append((t_clean, [s for s in s_list if s]))
    elif isinstance(ctx, list):
        for item in ctx:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                t_clean = str(item[0]).strip()
                sents = item[1]
                if t_clean:
                    s_list = [str(s).strip() for s in sents] if isinstance(sents, (list, tuple)) else [str(sents).strip()]
                    pairs.append((t_clean, [s for s in s_list if s]))
    elif isinstance(row.get("paragraphs"), list):
        for p in row["paragraphs"]:
            t_clean = str(p.get("title", "")).strip()
            txt = str(p.get("paragraph_text", "")).strip()
            if t_clean and txt:
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", txt) if s.strip()]
                pairs.append((t_clean, sents or [txt]))
    return pairs


def _extract_gold_supporting_titles(row: dict) -> List[str]:
    """Extract gold supporting document titles cleanly for 2Wiki / MuSiQue."""
    titles: List[str] = []
    sf = row.get("supporting_facts")
    if isinstance(sf, dict) and "title" in sf:
        titles = [str(t).strip() for t in sf["title"] if str(t).strip()]
    elif isinstance(sf, list):
        for item in sf:
            if isinstance(item, (list, tuple)) and item:
                t_clean = str(item[0]).strip()
                if t_clean:
                    titles.append(t_clean)
    if not titles and isinstance(row.get("paragraphs"), list):
        titles = [
            str(p.get("title", "")).strip()
            for p in row["paragraphs"]
            if p.get("is_supporting") and str(p.get("title", "")).strip()
        ]
    # Preserve order while deduplicating
    return list(dict.fromkeys(titles))


_CAP_SPAN_RE = re.compile(r"\b([A-Z][A-Za-z0-9\-']+(?:\s+(?:of|the|and|in|on|de|van|von|la|le|[A-Z][A-Za-z0-9\-']+)){1,4})\b")


def prepare_nonfreebase_qa(dataset_name: str, out_dir: Path, split: str = "validation", limit: int | None = 1000) -> None:
    """Prepare 2WikiMultihopQA or MuSiQue zero-leakage entity-mention multi-hop KGs."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Install HuggingFace `datasets` to load 2wiki/musique.") from exc

    repo_candidates = {
        "2wiki": ["xanhho/2WikiMultihopQA", "framolfese/2WikiMultihopQA", "scholarly-shadows-syndicate/2WikiMultihopQA"],
        "musique": ["bdsaglam/musique", "dgslibisey/MuSiQue"],
    }
    if dataset_name not in repo_candidates:
        raise ValueError(f"Unsupported non-Freebase dataset: {dataset_name}")

    split_candidates = [split] if split != "validation" else ["validation", "dev"]
    ds = None
    used_repo = None
    used_split = None
    last_err = None
    for repo in repo_candidates[dataset_name]:
        for sp_name in split_candidates:
            try:
                ds = load_dataset(repo, split=sp_name)
                used_repo = repo
                used_split = sp_name
                break
            except Exception as exc:
                last_err = f"{repo}[{sp_name}]: {exc}"
        if ds is not None:
            break
    if ds is None:
        raise RuntimeError(f"Failed loading {dataset_name}: {last_err}")

    info = getattr(ds, "info", None)
    lic = getattr(info, "license", "unknown") if info is not None else "unknown"
    print(f"Loaded {used_repo} (split={used_split}, reported_license={lic})", flush=True)

    rows_kept: List[dict] = []
    global_title_map: Dict[str, str] = {}
    for row in ds:
        if limit is not None and len(rows_kept) >= limit:
            break
        if row.get("answerable") is False:
            continue
        q = str(row.get("question", "")).strip()
        ans = row.get("answer", "")
        ans_list = [str(ans).strip()] if isinstance(ans, str) and str(ans).strip() else [str(a).strip() for a in row.get("answers", []) if str(a).strip()]
        aliases = [str(a).strip() for a in row.get("answer_aliases", []) if str(a).strip()]
        answer_strings = list(dict.fromkeys(ans_list + aliases))
        pairs = _extract_row_paragraphs(row)
        gold_titles = _extract_gold_supporting_titles(row)
        if not q or not answer_strings or not pairs or not gold_titles:
            continue
        for title, _ in pairs:
            if len(title) >= 4:
                global_title_map.setdefault(title.lower(), title)
        rows_kept.append({
            "question": q,
            "pairs": pairs,
            "gold_titles": gold_titles,
            "answer_strings": answer_strings,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    kb_tsv = out_dir / "kb.tsv"
    eval_jsonl = out_dir / f"eval_{split}.jsonl"
    meta_json = out_dir / "dataset_meta.json"

    seen_edges = set()
    seed_counts: List[int] = []
    ans_counts: List[int] = []
    with kb_tsv.open("w", encoding="utf-8") as f_kb, eval_jsonl.open("w", encoding="utf-8") as f_q:
        for item in rows_kept:
            q = item["question"]
            q_low = q.lower()
            pairs = item["pairs"]
            row_titles = [t for t, _ in pairs]
            row_title_set = set(row_titles)

            # Collect capitalized multi-word entity spans shared across >=2 paragraphs in this row
            span_to_titles: Dict[str, set[str]] = {}
            for t_i, sents in pairs:
                for sent in sents:
                    for sp_txt in _CAP_SPAN_RE.findall(sent):
                        if len(sp_txt) >= 5 and sp_txt not in row_title_set:
                            span_to_titles.setdefault(sp_txt, set()).add(t_i)
            shared_bridge_spans = {sp_txt for sp_txt, ts in span_to_titles.items() if len(ts) >= 2}

            for t_i, sents in pairs:
                other_titles = [t for t in row_titles if t != t_i and len(t) >= 3]
                for sent in sents:
                    sent_clean = sent.replace("\t", " ").strip()
                    if not sent_clean:
                        continue
                    rel_snip = sent_clean[:120]
                    s_low = sent_clean.lower()
                    # 1. Direct mention of any title in the row's paragraph pool
                    for t_j in other_titles:
                        matched = (
                            re.search(rf"\b{re.escape(t_j.lower())}\b", s_low) is not None
                            if len(t_j) <= 4
                            else (t_j.lower() in s_low)
                        )
                        if matched:
                            edge = (t_i, rel_snip, t_j)
                            if edge not in seen_edges:
                                seen_edges.add(edge)
                                f_kb.write(f"{edge[0]}\t{edge[1]}\t{edge[2]}\n")
                    # 2. Cross-row Wikipedia title mentions via capitalized spans
                    for sp_txt in _CAP_SPAN_RE.findall(sent_clean):
                        t_glob = global_title_map.get(sp_txt.lower())
                        if t_glob and t_glob != t_i:
                            edge = (t_i, rel_snip, t_glob)
                            if edge not in seen_edges:
                                seen_edges.add(edge)
                                f_kb.write(f"{edge[0]}\t{edge[1]}\t{edge[2]}\n")
                        if sp_txt in shared_bridge_spans:
                            for e_pair in ((t_i, rel_snip, sp_txt), (sp_txt, rel_snip, t_i)):
                                if e_pair not in seen_edges:
                                    seen_edges.add(e_pair)
                                    f_kb.write(f"{e_pair[0]}\t{e_pair[1]}\t{e_pair[2]}\n")

            # Zero-leakage seed selection from question string (longest-first match, fallback to lexical overlap)
            matched_seeds = [t for t in sorted(row_titles, key=len, reverse=True) if len(t) >= 3 and t.lower() in q_low]
            seeds = list(dict.fromkeys(matched_seeds))[:3]
            if not seeds:
                q_toks = set(re.findall(r"[a-z0-9]+", q_low))
                ranked_t = sorted(
                    row_titles,
                    key=lambda t: len(q_toks & set(re.findall(r"[a-z0-9]+", t.lower()))),
                    reverse=True,
                )
                seeds = ranked_t[:2]
            if not seeds:
                continue

            seed_set = set(seeds)
            answers = [t for t in item["gold_titles"] if t not in seed_set]
            if not answers:
                answers = item["gold_titles"]
            seed_counts.append(len(seeds))
            ans_counts.append(len(answers))
            f_q.write(json.dumps({
                "question": q,
                "seeds": seeds,
                "answers": answers,
                "answer_strings": item["answer_strings"],
            }) + "\n")

    meta = {
        "dataset": dataset_name,
        "hf_repo": used_repo,
        "split": used_split,
        "reported_license": lic,
        "num_triples": len(seen_edges),
        "num_queries": len(seed_counts),
        "avg_seeds": float(sum(seed_counts) / max(1, len(seed_counts))),
        "avg_answers": float(sum(ans_counts) / max(1, len(ans_counts))),
    }
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Prepared {dataset_name}: {len(seen_edges)} triples -> {kb_tsv}, {len(seed_counts)} queries -> {eval_jsonl}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["metaqa", "webqsp", "cwq", "2wiki", "musique"], required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--val-size", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--write-train-kb", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--local-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()

    out = args.out_dir or Path("data") / args.dataset
    limit = None if args.limit <= 0 else args.limit
    if args.dataset == "metaqa":
        prepare_metaqa(out, local_dir=args.local_dir, limit=limit)
    elif args.dataset in ("2wiki", "musique"):
        prepare_nonfreebase_qa(args.dataset, out, split=args.split if args.split != "test" else "validation", limit=limit)
    elif args.train_limit > 0 and args.dataset == "cwq":
        prepare_cwq_train_slice(out, limit=args.train_limit)
    elif args.val_size > 0:
        prepare_leakage_free_val_500(args.dataset, out, val_size=args.val_size, write_train_kb=args.write_train_kb)
    else:
        prepare_hf_kgqa(args.dataset, out, split=args.split, limit=limit)


if __name__ == "__main__":
    main()
