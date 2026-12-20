"""Build self-contained Kaggle GPU kernel bundles (base64 tar of src + experiments) cleanly."""

from __future__ import annotations

import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _build_repo_tar_b64() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for folder in ("src/dcqw_rag", "experiments"):
            dir_path = ROOT / folder
            for p in sorted(dir_path.glob("*.py")):
                arcname = f"{folder}/{p.name}"
                tf.add(p, arcname=arcname)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _write_kernel(out_dir: Path, slug: str, title: str, code_file: str, script_body: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": slug,
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / code_file).write_text(script_body, encoding="utf-8")


def build_stage2_and_vllm_bundles() -> None:
    b64_payload = _build_repo_tar_b64()
    print(f"Packed repo payload: {len(b64_payload)} base64 chars ({len(b64_payload) / 1024:.1f} KiB)")

    stage2_script = f'''import base64, io, json, os, shutil, subprocess, sys, tarfile
from pathlib import Path

WORK = Path("/tmp/dcqw_rag_repo")
WORK.mkdir(parents=True, exist_ok=True)
data = base64.b64decode("{b64_payload}")
with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
    kw = dict(filter="data") if hasattr(tarfile, "data_filter") else dict()
    tf.extractall(WORK, **kw)

env = os.environ.copy()
env["PYTHONPATH"] = f"{{WORK / 'src'}}:{{WORK}}"

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets", "sentence-transformers"], check=True)
pcst_res = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pcst_fast"], check=False)
print("PCST_FAST_PIP_EXIT:", pcst_res.returncode)

subprocess.run([
    sys.executable, str(WORK / "experiments/prepare_datasets.py"),
    "--dataset", "cwq", "--split", "test", "--out-dir", str(WORK / "data/cwq_test"), "--limit", "0",
], env=env, check=True)
subprocess.run([
    sys.executable, str(WORK / "experiments/prepare_datasets.py"),
    "--dataset", "cwq", "--val-size", "500", "--out-dir", str(WORK / "data/cwq_val"),
], env=env, check=True)
subprocess.run([
    sys.executable, str(WORK / "experiments/prepare_datasets.py"),
    "--dataset", "webqsp", "--split", "test", "--out-dir", str(WORK / "data/webqsp_test"), "--limit", "0",
], env=env, check=True)
subprocess.run([
    sys.executable, str(WORK / "experiments/prepare_datasets.py"),
    "--dataset", "webqsp", "--val-size", "500", "--out-dir", str(WORK / "data/webqsp_val"),
], env=env, check=True)

shutil.copyfile(WORK / "data/webqsp_val/borrowed_train_ids.json", "/kaggle/working/webqsp_borrowed_train_ids.json")

subprocess.run([
    sys.executable, str(WORK / "experiments/run_stage2_retrieval.py"),
    "--cwq-val-triples", str(WORK / "data/cwq_val/kb_val.tsv"),
    "--cwq-val-queries", str(WORK / "data/cwq_val/eval_val_500.jsonl"),
    "--cwq-test-triples", str(WORK / "data/cwq_test/kb.tsv"),
    "--cwq-test-queries", str(WORK / "data/cwq_test/eval_test.jsonl"),
    "--webqsp-val-triples", str(WORK / "data/webqsp_val/kb_val.tsv"),
    "--webqsp-val-queries", str(WORK / "data/webqsp_val/eval_val_500.jsonl"),
    "--webqsp-test-triples", str(WORK / "data/webqsp_test/kb.tsv"),
    "--webqsp-test-queries", str(WORK / "data/webqsp_test/eval_test.jsonl"),
    "--scorer", "dense",
    "--model", "BAAI/bge-small-en-v1.5",
    "--device", "cuda",
    "--cache-embeddings",
    "--check-bge-cache-queries", "50",
    "--resume",
    "--out-dir", "/kaggle/working",
], env=env, check=True)

print("STAGE2_COMPLETE")
'''

    vllm_preflight_script = '''import json, subprocess, sys, time
from pathlib import Path

pip_res = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=False)
info = {"vllm_pip_exit": pip_res.returncode}

import torch
info["torch_version"] = torch.__version__
info["cuda_available"] = bool(torch.cuda.is_available())
info["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
info["cuda_capability"] = list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else []

try:
    from vllm import LLM, SamplingParams
    t0 = time.perf_counter()
    llm = LLM(
        model="Qwen/Qwen2.5-7B-Instruct",
        dtype="half",
        kv_cache_dtype="float16",
        max_model_len=2048,
        gpu_memory_utilization=0.85,
    )
    tok = llm.get_tokenizer()
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for q in (
            "Answer with only the entity name: What is the capital of France?",
            "Answer with only the entity name: Who wrote Hamlet?",
            "Answer with only the entity name: Which planet is closest to the Sun?",
        )
    ]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=16))
    info["load_and_gen_s"] = round(time.perf_counter() - t0, 2)
    info["outputs"] = [o.outputs[0].text.strip() for o in outs]
    info["vllm_preflight_ok"] = True
except Exception as exc:
    info["vllm_preflight_ok"] = False
    info["error"] = repr(exc)

Path("/kaggle/working/vllm_t4_preflight.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print("VLLM_PREFLIGHT_RESULT", json.dumps(info))
'''

    _write_kernel(
        ROOT / "kaggle_kernels" / "kaggle_stage2",
        "dhanush5300/dcqw-rag-stage2-retrieval",
        "DCQW-RAG Stage 2 Retrieval & Audits",
        "run_stage2.py",
        stage2_script,
    )
    _write_kernel(
        ROOT / "kaggle_kernels" / "kaggle_vllm_preflight",
        "dhanush5300/dcqw-rag-vllm-t4-preflight",
        "DCQW-RAG vLLM Turing T4 Preflight",
        "run_vllm_preflight.py",
        vllm_preflight_script,
    )
    build_colab_stage2_notebook(b64_payload)
    build_colab_stage3_notebook(b64_payload)
    build_colab_stage4_notebook(b64_payload)


def _nb_cell(cell_type: str, source: str) -> dict:
    lines = [line + "\n" for line in source.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    base = {"cell_type": cell_type, "metadata": {}, "source": lines}
    if cell_type == "code":
        base["execution_count"] = None
        base["outputs"] = []
    return base


def build_colab_stage2_notebook(b64_payload: str) -> None:
    """Emit a self-contained Google Colab T4 GPU notebook for Stage 2 + vLLM preflight."""
    cell1_md = """# DCQW-RAG Stage 2 — Retrieval, Sparse Solver Audit & Controls (Colab T4 GPU)

**How to run (3 steps):**
1. Open **Runtime -> Change runtime type** and select **T4 GPU** (Hardware accelerator).
2. Click **Runtime -> Run all** (grant Google Drive access if prompted so all JSON results auto-save to `MyDrive/DCQW_RAG_Stage2`).
3. When Cell 6 completes (~45–60 min), download `/content/dcqw_stage2_results.zip` (or copy from your Google Drive folder `MyDrive/DCQW_RAG_Stage2`)."""

    cell2_gpu = '''from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise RuntimeError("No CUDA GPU detected! Go to Runtime -> Change runtime type -> T4 GPU and re-run.")

print("PyTorch:", torch.__version__, "| GPU:", torch.cuda.get_device_name(0), "| Capability:", torch.cuda.get_device_capability(0))

OUT_DIR = Path("/content/stage2_outputs")
try:
    from google.colab import drive  # type: ignore

    drive.mount("/content/drive")
    OUT_DIR = Path("/content/drive/MyDrive/DCQW_RAG_Stage2")
    print("Mounted Google Drive -> saving outputs to:", OUT_DIR)
except Exception as exc:
    print("Google Drive not mounted (using local Colab disk):", exc)

OUT_DIR.mkdir(parents=True, exist_ok=True)'''

    cell3_unpack = f'''import base64, io, os, subprocess, sys, tarfile
from pathlib import Path

WORK = Path("/content/dcqw_rag_repo")
WORK.mkdir(parents=True, exist_ok=True)
data = base64.b64decode("{b64_payload}")
with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
    kw = dict(filter="data") if hasattr(tarfile, "data_filter") else dict()
    tf.extractall(WORK, **kw)

os.environ["PYTHONPATH"] = f"{{WORK / 'src'}}:{{WORK}}"
if str(WORK / "src") not in sys.path:
    sys.path.insert(0, str(WORK / "src"))
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets", "sentence-transformers"], check=True)
pcst_res = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pcst_fast"], check=False)
try:
    import pcst_fast  # noqa: F401
    print("pcst_fast installed cleanly (pip exit:", pcst_res.returncode, ")")
except ImportError:
    print("pcst_fast unavailable (pip exit:", pcst_res.returncode, ") -> using PCST-Cosine-TieBreak cleanly")'''

    cell4_prep = '''import os, shutil, subprocess, sys
from pathlib import Path

WORK = Path("/content/dcqw_rag_repo")
env = os.environ.copy()
env["PYTHONPATH"] = f"{WORK / 'src'}:{WORK}"

jobs = [
    ["--dataset", "cwq", "--split", "test", "--out-dir", str(WORK / "data/cwq_test"), "--limit", "0"],
    ["--dataset", "cwq", "--val-size", "500", "--out-dir", str(WORK / "data/cwq_val")],
    ["--dataset", "webqsp", "--split", "test", "--out-dir", str(WORK / "data/webqsp_test"), "--limit", "0"],
    ["--dataset", "webqsp", "--val-size", "500", "--out-dir", str(WORK / "data/webqsp_val")],
]
for args in jobs:
    print("Preparing:", " ".join(args))
    subprocess.run([sys.executable, str(WORK / "experiments/prepare_datasets.py"), *args], env=env, check=True)

shutil.copyfile(WORK / "data/webqsp_val/borrowed_train_ids.json", OUT_DIR / "webqsp_borrowed_train_ids.json")
print("Dataset preparation complete.")'''

    cell5_run = '''import os, subprocess, sys
from pathlib import Path

WORK = Path("/content/dcqw_rag_repo")
env = os.environ.copy()
env["PYTHONPATH"] = f"{WORK / 'src'}:{WORK}"

cmd = [
    sys.executable, "-u", str(WORK / "experiments/run_stage2_retrieval.py"),
    "--cwq-val-triples", str(WORK / "data/cwq_val/kb_val.tsv"),
    "--cwq-val-queries", str(WORK / "data/cwq_val/eval_val_500.jsonl"),
    "--cwq-test-triples", str(WORK / "data/cwq_test/kb.tsv"),
    "--cwq-test-queries", str(WORK / "data/cwq_test/eval_test.jsonl"),
    "--webqsp-val-triples", str(WORK / "data/webqsp_val/kb_val.tsv"),
    "--webqsp-val-queries", str(WORK / "data/webqsp_val/eval_val_500.jsonl"),
    "--webqsp-test-triples", str(WORK / "data/webqsp_test/kb.tsv"),
    "--webqsp-test-queries", str(WORK / "data/webqsp_test/eval_test.jsonl"),
    "--scorer", "dense",
    "--model", "BAAI/bge-small-en-v1.5",
    "--device", "cuda",
    "--cache-embeddings",
    "--check-bge-cache-queries", "50",
    "--resume",
    "--out-dir", str(OUT_DIR),
]
proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
ret = proc.wait()
if ret != 0:
    raise subprocess.CalledProcessError(ret, cmd)
print("STAGE2_COMPLETE")'''

    cell6_summary = '''import json, zipfile
from pathlib import Path

expected_files = [
    "stage2_preflight.json",
    "stage2_sparse_audit.json",
    "stage2_mcwf_audit.json",
    "stage2_cwq_val_and_test.json",
    "stage2_webqsp_val_and_test.json",
    "stage2_cwq_beam_caps.json",
]

pre = json.loads((OUT_DIR / "stage2_preflight.json").read_text(encoding="utf-8"))
print("Preflight:", {k: pre[k] for k in ("gpu_name", "has_pcst_fast", "bge_cache_equivalence")})

sp = json.loads((OUT_DIR / "stage2_sparse_audit.json").read_text(encoding="utf-8"))
print("Sparse Audit by Cap:")
for cap, s in sp["summary_by_cap"].items():
    print(f"  cap={cap}: top20={s['mean_top20_jaccard_c128']:.4f} l2={s['mean_l2_err_c128']:.2e} dense={s['dense_ms']:.1f}ms sparse128={s['sparse_c128_ms']:.1f}ms sparse64={s['sparse_c64_ms']:.1f}ms max_norm={s['max_norm_bound']:.1f}")

mc = json.loads((OUT_DIR / "stage2_mcwf_audit.json").read_text(encoding="utf-8"))
print("MCWF Audit:")
for row in mc["sweep"]:
    print(f"  {row['label']:<28} MRR={row['mrr']:.4f} R@5={row['r5']:.4f} L1_vs_w0={row['mean_l1_from_omega0']:.4f}")

for ds_name, fname in (("CWQ", "stage2_cwq_val_and_test.json"), ("WebQSP", "stage2_webqsp_val_and_test.json")):
    d = json.loads((OUT_DIR / fname).read_text(encoding="utf-8"))
    print(f"{ds_name} Test (evaluated={d['test']['evaluated_queries']}/{d['test']['total_queries']}):")
    for m, st in d["test"]["summary"].items():
        print(f"  {m:<24} R@1={st['r1']:.3f} R@5={st['r5']:.3f} MRR={st['mrr']:.4f} NDCG@5={st['ndcg5']:.3f} Tie%={st['ties']*100:.1f}%")

bc = json.loads((OUT_DIR / "stage2_cwq_beam_caps.json").read_text(encoding="utf-8"))
print("CWQ Beam Caps:", list(bc["caps"].keys()))

zip_path = Path("/content/dcqw_stage2_results.zip")
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUT_DIR.glob("*.json")):
        zf.write(p, arcname=p.name)
print("Saved zip:", zip_path, "| Missing JSONs:", [f for f in expected_files if not (OUT_DIR / f).exists()])

try:
    from google.colab import files  # type: ignore

    files.download(str(zip_path))
except Exception as exc:
    print("Manual download needed from /content/dcqw_stage2_results.zip or Drive:", exc)'''

    cell7_vllm = '''import json, subprocess, sys, time, zipfile
from pathlib import Path

pip_res = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=False)
info = {"vllm_pip_exit": pip_res.returncode}

import torch
info["torch_version"] = torch.__version__
info["cuda_available"] = bool(torch.cuda.is_available())
info["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
info["cuda_capability"] = list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else []

try:
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(
        model="Qwen/Qwen2.5-7B-Instruct",
        dtype="half",
        kv_cache_dtype="float16",
        max_model_len=2048,
        gpu_memory_utilization=0.85,
    )
    tok = llm.get_tokenizer()
    prompts = [
        tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        for q in (
            "Answer with only the entity name: What is the capital of France?",
            "Answer with only the entity name: Who wrote Hamlet?",
            "Answer with only the entity name: Which planet is closest to the Sun?",
        )
    ]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=16))
    info["load_and_gen_s"] = round(time.perf_counter() - t0, 2)
    info["outputs"] = [o.outputs[0].text.strip() for o in outs]
    info["vllm_preflight_ok"] = True
except Exception as exc:
    info["vllm_preflight_ok"] = False
    info["error"] = repr(exc)

(OUT_DIR / "vllm_t4_preflight.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
zip_path = Path("/content/dcqw_stage2_results.zip")
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUT_DIR.glob("*.json")):
        zf.write(p, arcname=p.name)
print("VLLM_PREFLIGHT_RESULT", json.dumps(info))'''

    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            _nb_cell("markdown", cell1_md),
            _nb_cell("code", cell2_gpu),
            _nb_cell("code", cell3_unpack),
            _nb_cell("code", cell4_prep),
            _nb_cell("code", cell5_run),
            _nb_cell("code", cell6_summary),
            _nb_cell("code", cell7_vllm),
        ],
    }
    out_nb = ROOT / "notebooks" / "DCQW_RAG_Stage2_Colab.ipynb"
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    out_nb.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Wrote Colab notebook: {out_nb} ({out_nb.stat().st_size / 1024:.1f} KiB)")


def build_colab_stage3_notebook(b64_payload: str) -> None:
    """Emit a self-contained Google Colab L4 GPU notebook for Stage 3 (Cross-KG + Neural Baselines)."""
    cell1_md = """# DCQW-RAG Stage 3 — Non-Freebase Cross-KG (`2Wiki` & `MuSiQue`) & Supervised Neural Baselines (Colab L4 GPU)

**How to run (3 steps, ~25–35 min total):**
1. Open **Runtime -> Change runtime type** and select **L4 GPU** (or T4 GPU).
2. Click **Runtime -> Run all** (grant Google Drive access if prompted so all JSONs auto-save to `MyDrive/DCQW_RAG_Stage3`).
3. When Cell 6 completes, copy `MyDrive/DCQW_RAG_Stage3/*.json` (or `/content/dcqw_stage3_results.zip`)."""

    cell2_gpu = '''from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise RuntimeError("No CUDA GPU detected! Go to Runtime -> Change runtime type -> L4 GPU and re-run.")

print("PyTorch:", torch.__version__, "| GPU:", torch.cuda.get_device_name(0), "| Capability:", torch.cuda.get_device_capability(0))

OUT_DIR = Path("/content/stage3_outputs")
try:
    from google.colab import drive  # type: ignore

    drive.mount("/content/drive")
    OUT_DIR = Path("/content/drive/MyDrive/DCQW_RAG_Stage3")
    print("Mounted Google Drive -> saving outputs to:", OUT_DIR)
except Exception as exc:
    print("Google Drive not mounted (using local Colab disk):", exc)

OUT_DIR.mkdir(parents=True, exist_ok=True)'''

    cell3_unpack = f'''import base64, io, os, subprocess, sys, tarfile
from pathlib import Path

WORK = Path("/content/dcqw_rag_repo")
WORK.mkdir(parents=True, exist_ok=True)
data = base64.b64decode("{b64_payload}")
with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
    kw = dict(filter="data") if hasattr(tarfile, "data_filter") else dict()
    tf.extractall(WORK, **kw)

os.environ["PYTHONPATH"] = f"{{WORK / 'src'}}:{{WORK}}"
if str(WORK / "src") not in sys.path:
    sys.path.insert(0, str(WORK / "src"))
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets", "sentence-transformers"], check=True)
pcst_res = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pcst_fast"], check=False)
try:
    import pcst_fast  # noqa: F401
    print("pcst_fast installed cleanly (pip exit:", pcst_res.returncode, ")")
except ImportError:
    print("pcst_fast unavailable (pip exit:", pcst_res.returncode, ") -> using PCST-Cosine-TieBreak cleanly")'''

    cell4_prep = '''import os, shutil, subprocess, sys
from pathlib import Path

WORK = Path("/content/dcqw_rag_repo")
env = os.environ.copy()
env["PYTHONPATH"] = f"{WORK / 'src'}:{WORK}"

jobs = [
    ["--dataset", "cwq", "--train-limit", "2500", "--out-dir", str(WORK / "data/cwq_train")],
    ["--dataset", "cwq", "--val-size", "500", "--out-dir", str(WORK / "data/cwq_val")],
    ["--dataset", "cwq", "--split", "test", "--out-dir", str(WORK / "data/cwq_test"), "--limit", "0"],
    ["--dataset", "webqsp", "--split", "test", "--out-dir", str(WORK / "data/webqsp_test"), "--limit", "0"],
    ["--dataset", "2wiki", "--split", "validation", "--out-dir", str(WORK / "data/2wiki"), "--limit", "1000"],
    ["--dataset", "musique", "--split", "validation", "--out-dir", str(WORK / "data/musique"), "--limit", "1000"],
]
for args in jobs:
    print("Preparing:", " ".join(args), flush=True)
    subprocess.run([sys.executable, str(WORK / "experiments/prepare_datasets.py"), *args], env=env, check=True)

shutil.copyfile(WORK / "data/2wiki/dataset_meta.json", OUT_DIR / "2wiki_dataset_meta.json")
shutil.copyfile(WORK / "data/musique/dataset_meta.json", OUT_DIR / "musique_dataset_meta.json")
print("Stage 3 datasets prepared cleanly.", flush=True)'''

    cell5_run = '''import os, subprocess, sys
from pathlib import Path

WORK = Path("/content/dcqw_rag_repo")
env = os.environ.copy()
env["PYTHONPATH"] = f"{WORK / 'src'}:{WORK}"

cmd = [
    sys.executable, "-u", str(WORK / "experiments/run_stage3_crosskg_neural.py"),
    "--cwq-train-triples", str(WORK / "data/cwq_train/kb_train.tsv"),
    "--cwq-train-queries", str(WORK / "data/cwq_train/train_slice.jsonl"),
    "--cwq-val-triples", str(WORK / "data/cwq_val/kb_val.tsv"),
    "--cwq-val-queries", str(WORK / "data/cwq_val/eval_val_500.jsonl"),
    "--cwq-test-triples", str(WORK / "data/cwq_test/kb.tsv"),
    "--cwq-test-queries", str(WORK / "data/cwq_test/eval_test.jsonl"),
    "--webqsp-test-triples", str(WORK / "data/webqsp_test/kb.tsv"),
    "--webqsp-test-queries", str(WORK / "data/webqsp_test/eval_test.jsonl"),
    "--twowiki-triples", str(WORK / "data/2wiki/kb.tsv"),
    "--twowiki-queries", str(WORK / "data/2wiki/eval_validation.jsonl"),
    "--musique-triples", str(WORK / "data/musique/kb.tsv"),
    "--musique-queries", str(WORK / "data/musique/eval_validation.jsonl"),
    "--scorer", "dense",
    "--model", "BAAI/bge-small-en-v1.5",
    "--device", "cuda",
    "--cache-embeddings",
    "--train-limit", "2500",
    "--epochs", "20",
    "--resume",
    "--out-dir", str(OUT_DIR),
]
s2_cwq = Path("/content/drive/MyDrive/DCQW_RAG_Stage2/stage2_cwq_val_and_test.json")
if s2_cwq.exists():
    cmd.extend(["--stage2-cwq-json", str(s2_cwq)])

proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
ret = proc.wait()
if ret != 0:
    raise subprocess.CalledProcessError(ret, cmd)
print("STAGE3_COMPLETE")'''

    cell6_summary = '''import json, zipfile
from pathlib import Path

tr = json.loads((OUT_DIR / "stage3_neural_training.json").read_text(encoding="utf-8"))
print("=== Supervised Neural Training ===")
for k, r in tr.items():
    print(f"  {k:<16} params={r['num_params']} train={r['train_queries']} val={r['val_queries']} best_cfg={r['best_config']} val_MRR={r['best_val_mrr']:.4f} time={r['train_seconds']:.1f}s")

expected = [
    ("CWQ In-Domain", "stage3_cwq_neural_vs_dcqw.json"),
    ("WebQSP Zero-Shot", "stage3_webqsp_transfer.json"),
    ("2Wiki Zero-Shot", "stage3_2wiki_transfer.json"),
    ("MuSiQue Zero-Shot", "stage3_musique_transfer.json"),
]
for title, fn in expected:
    d = json.loads((OUT_DIR / fn).read_text(encoding="utf-8"))
    print(f"\\n=== {title} (eval={d['evaluated_queries']}/{d['total_queries']}, cov={d['coverage']*100:.1f}%) ===")
    for m, s in d["summary"].items():
        print(f"  {m:<28} R@1={s['r1']:.3f} R@5={s['r5']:.3f} R@20={s['r20']:.3f} MRR={s['mrr']:.4f} NDCG@5={s['ndcg5']:.3f}")

zip_path = Path("/content/dcqw_stage3_results.zip")
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUT_DIR.glob("*.json")):
        zf.write(p, arcname=p.name)
print("Saved zip:", zip_path)
try:
    from google.colab import files  # type: ignore

    files.download(str(zip_path))
except Exception as exc:
    print("Copy directly from Drive folder:", OUT_DIR, "|", exc)'''

    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "L4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            _nb_cell("markdown", cell1_md),
            _nb_cell("code", cell2_gpu),
            _nb_cell("code", cell3_unpack),
            _nb_cell("code", cell4_prep),
            _nb_cell("code", cell5_run),
            _nb_cell("code", cell6_summary),
        ],
    }
    out_nb = ROOT / "notebooks" / "DCQW_RAG_Stage3_Colab.ipynb"
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    out_nb.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Wrote Colab notebook: {out_nb} ({out_nb.stat().st_size / 1024:.1f} KiB)")


def build_colab_stage4_notebook(b64_payload: str) -> None:
    """Emit a self-contained Colab A100/L4 notebook for Stage 4 single-backend vLLM 2-LLM QA."""
    cell1_md = """# DCQW-RAG Stage 4 — Single-Backend `vLLM` 2-LLM Downstream QA & Error Analysis (Colab A100 / L4 GPU)

**How to run (3 steps, ~20–30 min on `A100 GPU` or ~40–55 min on `L4 GPU`):**
1. Open **Runtime -> Change runtime type** and select **A100 GPU** (recommended) or **L4 GPU**.
2. Click **Runtime -> Run all** (grant Google Drive access if prompted so contexts + QA JSONs auto-save to `MyDrive/DCQW_RAG_Stage4`).
3. Wait for Cell 7 to finish printing the full Qwen2.5-7B & Llama-3.1-8B tables + E1–E4 error breakdown and zipping `dcqw_stage4_results.zip`."""

    cell2_gpu = '''from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise RuntimeError("No CUDA GPU detected! Go to Runtime -> Change runtime type -> A100 GPU (or L4 GPU).")

props = torch.cuda.get_device_properties(0)
print(
    f"PyTorch: {torch.__version__} | GPU: {torch.cuda.get_device_name(0)} "
    f"| Capability: {torch.cuda.get_device_capability(0)} | VRAM: {props.total_memory / 1e9:.1f} GB"
)

OUT_DIR = Path("/content/stage4_outputs")
try:
    from google.colab import drive  # type: ignore

    drive.mount("/content/drive")
    OUT_DIR = Path("/content/drive/MyDrive/DCQW_RAG_Stage4")
    print("Mounted Google Drive -> saving outputs to:", OUT_DIR)
except Exception as exc:
    print("Google Drive not mounted (using local Colab disk):", exc)

OUT_DIR.mkdir(parents=True, exist_ok=True)'''

    cell3_prep_ctx = f'''import base64, io, os, subprocess, sys, tarfile
from pathlib import Path

WORK = Path("/content/dcqw_rag_repo")
WORK.mkdir(parents=True, exist_ok=True)
data = base64.b64decode("{b64_payload}")
with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
    kw = dict(filter="data") if hasattr(tarfile, "data_filter") else dict()
    tf.extractall(WORK, **kw)

env = os.environ.copy()
env["PYTHONPATH"] = f"{{WORK / 'src'}}:{{WORK}}"

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets", "sentence-transformers"], check=True)
pcst_res = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pcst_fast"], check=False)
print("pcst_fast pip exit:", pcst_res.returncode, flush=True)

for ds in ("cwq", "webqsp"):
    print(f"Preparing {{ds}} test split...", flush=True)
    subprocess.run([
        sys.executable, str(WORK / "experiments/prepare_datasets.py"),
        "--dataset", ds, "--split", "test", "--out-dir", str(WORK / f"data/{{ds}}_test"), "--limit", "0",
    ], env=env, check=True)

ctx_path = OUT_DIR / "stage4_contexts.json"
cmd = [
    sys.executable, "-u", str(WORK / "experiments/run_q1_llm_qa.py"),
    "--cwq-triples", str(WORK / "data/cwq_test/kb.tsv"),
    "--cwq-queries", str(WORK / "data/cwq_test/eval_test.jsonl"),
    "--webqsp-triples", str(WORK / "data/webqsp_test/kb.tsv"),
    "--webqsp-queries", str(WORK / "data/webqsp_test/eval_test.jsonl"),
    "--scorer", "dense",
    "--embed-model", "BAAI/bge-small-en-v1.5",
    "--cache-embeddings",
    "--include-pcst-fast",
    "--device", "cuda",
    "--prepare-only",
    "--resume",
    "--save-contexts", str(ctx_path),
]
s2_cwq = Path("/content/drive/MyDrive/DCQW_RAG_Stage2/stage2_cwq_val_and_test.json")
s2_web = Path("/content/drive/MyDrive/DCQW_RAG_Stage2/stage2_webqsp_val_and_test.json")
if s2_cwq.exists():
    cmd.extend(["--cwq-stage2-json", str(s2_cwq)])
if s2_web.exists():
    cmd.extend(["--webqsp-stage2-json", str(s2_web)])

proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
ret = proc.wait()
if ret != 0:
    raise subprocess.CalledProcessError(ret, cmd)'''

    cell4_vllm_install = '''import subprocess, sys

print("Installing vLLM (after BGE contexts are safely saved)...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
import vllm
print("vLLM version:", vllm.__version__)'''

    cell5_qwen = '''import os, subprocess, sys
from pathlib import Path

WORK = Path("/content/dcqw_rag_repo")
env = os.environ.copy()
env["PYTHONPATH"] = f"{WORK / 'src'}:{WORK}"

cmd = [
    sys.executable, "-u", str(WORK / "experiments/run_q1_llm_qa.py"),
    "--cwq-triples", str(WORK / "data/cwq_test/kb.tsv"),
    "--cwq-queries", str(WORK / "data/cwq_test/eval_test.jsonl"),
    "--webqsp-triples", str(WORK / "data/webqsp_test/kb.tsv"),
    "--webqsp-queries", str(WORK / "data/webqsp_test/eval_test.jsonl"),
    "--load-contexts", str(OUT_DIR / "stage4_contexts.json"),
    "--backend", "vllm",
    "--tensor-parallel-size", "1",
    "--max-new-tokens", "48",
    "--llm-candidates", "Qwen/Qwen2.5-7B-Instruct",
    "--primary-ref", "DCQW-Prized-PCST",
    "--resume",
    "--out", str(OUT_DIR / "stage4_qa_qwen25_7b.json"),
]
proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
ret = proc.wait()
if ret != 0:
    raise subprocess.CalledProcessError(ret, cmd)'''

    cell6_llama = '''import os, subprocess, sys
from pathlib import Path

WORK = Path("/content/dcqw_rag_repo")
env = os.environ.copy()
env["PYTHONPATH"] = f"{WORK / 'src'}:{WORK}"

cmd = [
    sys.executable, "-u", str(WORK / "experiments/run_q1_llm_qa.py"),
    "--cwq-triples", str(WORK / "data/cwq_test/kb.tsv"),
    "--cwq-queries", str(WORK / "data/cwq_test/eval_test.jsonl"),
    "--webqsp-triples", str(WORK / "data/webqsp_test/kb.tsv"),
    "--webqsp-queries", str(WORK / "data/webqsp_test/eval_test.jsonl"),
    "--load-contexts", str(OUT_DIR / "stage4_contexts.json"),
    "--backend", "vllm",
    "--tensor-parallel-size", "1",
    "--max-new-tokens", "48",
    "--llm-candidates",
    "NousResearch/Meta-Llama-3.1-8B-Instruct",
    "unsloth/Meta-Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "--primary-ref", "DCQW-Prized-PCST",
    "--resume",
    "--out", str(OUT_DIR / "stage4_qa_llama31_8b.json"),
]
proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
ret = proc.wait()
if ret != 0:
    raise subprocess.CalledProcessError(ret, cmd)'''

    cell7_summary = '''import json, zipfile
from pathlib import Path

qa_files = ["stage4_qa_qwen25_7b.json", "stage4_qa_llama31_8b.json"]
for fn in qa_files:
    p = OUT_DIR / fn
    if not p.exists():
        print("MISSING:", fn)
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    print(f"================ {d['model']} (backend={d['backend']}) ================")
    for ds_name, ds_val in d["datasets"].items():
        print(f"\\n--- {ds_name.upper()} (ref={ds_val.get('ref_arm')}) ---")
        for m, st in ds_val["summary"].items():
            et = st.get("error_taxonomy_hit1", {})
            print(
                f"  {m:<28} EM={st['strict_em']:.3f} Hit@1={st['hit1']:.3f} F1={st['token_f1']:.3f} "
                f"AllHit1={st['all_query_hit1_with_fallback']:.3f} Toks={st['avg_tokens']:.0f} "
                f"E1-4={et.get('E1_entity_linking_miss', '-')}/{et.get('E2_subgraph_miss', '-')}/{et.get('E3_context_cutoff', '-')}/{et.get('E4_reader_failure', '-')}"
            )
        print("  Holm Hit@1 vs DCQW-Prized-PCST:", {k: (round(v["delta_hit1"], 4), round(v["p_holm"], 4)) for k, v in ds_val.get("significance_hit1", {}).items()})

zip_path = Path("/content/dcqw_stage4_results.zip")
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fn in qa_files:
        fp = OUT_DIR / fn
        if fp.exists():
            zf.write(fp, arcname=fn)
print("Saved compact zip (excluding large contexts):", zip_path)
try:
    from google.colab import files  # type: ignore

    files.download(str(zip_path))
except Exception as exc:
    print("Copy directly from Drive folder:", OUT_DIR, "|", exc)'''

    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "A100"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            _nb_cell("markdown", cell1_md),
            _nb_cell("code", cell2_gpu),
            _nb_cell("code", cell3_prep_ctx),
            _nb_cell("code", cell4_vllm_install),
            _nb_cell("code", cell5_qwen),
            _nb_cell("code", cell6_llama),
            _nb_cell("code", cell7_summary),
        ],
    }
    out_nb = ROOT / "notebooks" / "DCQW_RAG_Stage4_Colab.ipynb"
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    out_nb.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Wrote Colab notebook: {out_nb} ({out_nb.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    build_stage2_and_vllm_bundles()
