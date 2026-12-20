# DCQW-RAG: Dissipative Quantum Resolvent Walks for Multi-Hop Knowledge Graph Retrieval

Official code, verified experimental results, plotting scripts, and LaTeX manuscripts for:

> **Dissipative Quantum Resolvent Walks for Multi-Hop Knowledge Graph Retrieval**  
> **Gurusigaamani Ayyanar Muthulingam**\*, **Sankara Mahalingam M**†, **Dhanush S**†, **N. PeddaPeeraiah**†, and **P. Gurunath Reddy**†  
> Department of Computer Science and Engineering, Kalasalingam Academy of Research and Education, Anand Nagar, Krishnankovil, 626126, Tamilnadu, India  
> (\*Corresponding author: `gurusigaamani@klu.ac.in` · †Equal contribution)

---

## Overview

**DCQW-RAG** is a training-free, open-quantum operator framework for multi-hop Knowledge Graph (KG) retrieval that addresses *hub absorption*, *rank degeneracy*, and *multi-hop signal dilution* in Personalized PageRank (PPR) without the non-convergence of unitary quantum walks.

- **Unified Four-Term GKSL Master Equation:** Couples a query-conditioned Hermitian Complex Unit Gain Graph Hamiltonian $H(q) = H_{\mathrm{chiral}} + V_q$ with directed Lindblad jumps ($\omega \in [0, 1]$), continuous-time seed reset ($\eta_0 > 0$), and query-gated hop/hub damping ($\Delta\eta(u), \lambda(u)$). Setting $\omega = 1$ ($\beta=\mu_{\mathrm{hub}}=\lambda_0=0$) reduces **exactly** to Classical PPR with $\alpha = \eta_0/(1+\eta_0)$.
- **Theoretical Guarantees:** Unconditional uniqueness and exponential mixing $\|\rho(t) - \rho_\infty\|_1 \le 2e^{-\eta_0 t}$ on arbitrary directed or disconnected subgraphs (Theorem 1), cycle symmetry breaking for $\omega > 0$ (Proposition 1(b)), and an exact $O(n_q)$-memory renewal integral at $\omega = \lambda_0 = 0$ (Proposition 1(c)).
- **Scalable Solvers:** Dense exact GPU `matrix_exp`, zero-sync **Restarted Sparse Arnoldi Krylov** ($O(\mathrm{nnz}\cdot K)$), and exact-propagator **Gillespie MCWF** unraveling ($\omega > 0$).
- **Downstream Systems Integration:** **DCQW-Prized-PCST** feeds min-max normalized stationary mass into Steiner-tree node prizes (reducing algebraically to `PCST-Proxy` at $\lambda = 0$), evaluated strictly against equal-budget walk-prized controls (`CTRW-Prized-PCST`, `PPR-Bidir-Prized-PCST`) and exact C++ `pcst_fast`.

---

## Key Verified Results

| Benchmark / Audit | Headline Result | Key Comparison / Boundary |
| :--- | :--- | :--- |
| **Full `RoG-cwq` (`1,851/3,531`)** | `DCQW-Prized-PCST` **#1 MRR = `0.2806`**, `R@5 = 0.379`, `R@20 = 0.667` | `+5.0%–6.2%` `R@20` over classical walk-prized hybrids; standalone `DCQW-Resolvent-GPU` cuts ties to **`0.2%`** (`0.2648` MRR, `+0.0395` over `PPR-Bidir-Tuned`, $p_{\mathrm{Holm}} < 0.0001$) |
| **Full `RoG-webqsp` (`1,081/1,628`)** | `DCQW-Prized-PCST` MRR = `0.3270` (`+0.0535` vs. standalone DCQW) | 1-hop regime boundary: standalone `PCST-Proxy` / `PCST-Cosine-TieBreak` leads (`0.4874 / 0.4873` MRR) |
| **Open-Quantum ENAQT (`N=120` CWQ, 512 traj.)** | **Observed peak (tested $\omega \le 0.20$ grid): MRR = `0.2986`**, `R@5 = 0.4042` at $\omega = 0.20, \lambda_0 = 0.02$ | Outperforms both coherent $\omega = 0$ (`0.2897`) and classical $\omega = 1.0$ (`0.2465`) |
| **Restarted Sparse Arnoldi (`N=100`, L4)** | `max l2 <= 7.84e-12`, **`1.0000` top-20 Jaccard** (up to degree `1,840`) | `1.16x` latency growth vs. `5.58x` for dense `matrix_exp` ($n_q: 300 \to 1{,}000$) |
| **Zero-Shot Cross-KG (`2Wiki` / `MuSiQue`)** | `DCQW-Resolvent-GPU`: **`0.5887`** (`DCQW-NoGate`: **`0.6013`**) / **`0.4296`** MRR | Beats CWQ-supervised GNNs by **`+4.7%–14.7%` MRR** ($p_{\mathrm{Holm}} \le 0.0045$); classical walks lead on hub-free Wikipedia graphs |
| **Unified `vLLM` QA (`CWQ` Hit@1)** | `DCQW-Prized-PCST` **#1 graph-path retriever**: `Qwen2.5-7B` **`0.4279`**, `Llama-3.1-8B` **`0.4160`** | Lowest context-cutoff errors (`E3 = 707 / 718`); flat disconnected `Plain-Cosine` reaches `0.4824 / 0.5008` using `+44%–49%` more prompt tokens (`602–611` vs. `404–429`) |

---

## Repository Structure

```text
DCQW-RAG/
├── src/dcqw_rag/               # Core library
│   ├── graph.py                # Directed KG & bounded BFS/beam subgraph extraction
│   ├── operators.py            # Hermitian H(q) & 4-term GKSL/Lindblad rates
│   ├── solvers.py              # Dense matrix_exp, Restarted Sparse Arnoldi, Gillespie MCWF
│   ├── encoders.py             # TF-IDF & sharpened dense BGE node/edge scorers
│   ├── baselines.py            # Classical PPR, CTRW, Unitary CTQW, QAFD-RAG, HippoRAG2, PCST hybrids
│   ├── neural_baselines.py     # SubgraphRAG-DDE & InHouse-QGAT supervised baselines
│   ├── metrics.py              # Retrieval metrics, diagnostics, paired bootstrap & Holm-Bonferroni
│   └── rag_pipeline.py         # Path-guided context serialization & LLM client
├── experiments/                # Reproducible benchmark, audit, & plotting scripts
│   ├── run_synthetic_h1_h3.py  # Analytical motif & 60-query synthetic stress suite
│   ├── run_stage2_retrieval.py # Stage 2: Sparse audit, MCWF ENAQT, full CWQ/WebQSP equal-budget suite
│   ├── run_stage3_crosskg_neural.py # Stage 3: GNN training & zero-shot 2Wiki/MuSiQue transfer
│   ├── run_q1_llm_qa.py        # Stage 4: Single-backend vLLM FP16 chat-templated QA
│   └── plot_paper_figures.py   # Regenerates vector PDF & PNG figures (Figs. 4–9)
├── tests/                      # Unit tests (core theorems, PPR limit, lambda=0 PCST identity)
├── notebooks/                  # Self-contained Colab/Kaggle GPU notebooks (Stages 2–4)
├── dcqw_stage2_results/        # Preserved Stage 2 JSON outputs + borrowed WebQSP IDs
├── DCQW_RAG_Stage3/            # Preserved Stage 3 JSON outputs & trained GNN checkpoints (.pt)
├── dcqw_stage4_results/        # Preserved Stage 4 vLLM QA JSON outputs (Qwen2.5-7B, Llama-3.1-8B)
├── paper/                      # Compiled PDFs & regenerated figure assets
│   ├── DCQW_RAG_SingleColumn_LNCS.pdf
│   └── DCQW_RAG_DoubleColumn_IEEE.pdf
├── paper_single_lncs/          # Springer LNCS LaTeX source (main.tex, llncs.cls, fig2–fig9 PDFs)
├── paper_double_col/           # IEEEtran double-column LaTeX source (main.tex, fig2–fig9 PDFs)
└── paper_elsevier_kbs/         # Elsevier Knowledge-Based Systems elsarticle source + cover letter & highlights
```

---

## Quickstart

### 1. Install (CPU Core & Tests)
```bash
pip install -e .[dev]
```
For GPU experiments (`PyTorch`, `sentence-transformers`), install the optional GPU extras:
```bash
pip install -e .[gpu,dev]
```

### 2. Verify Core Theorems & Unit Tests
```bash
pytest tests/test_core_theorems.py
```

### 3. Reproduce Synthetic Verification & Paper Figures
```bash
python experiments/run_synthetic_h1_h3.py
python experiments/plot_paper_figures.py
```

### 4. Full GPU Reproduction (Stages 2–4)
All full-split Freebase, cross-KG, and `vLLM` QA evaluations can be reproduced directly on Google Colab (L4) or Kaggle GPUs using the self-contained notebooks in `notebooks/`:
- `notebooks/DCQW_RAG_Stage2_Colab.ipynb` — Preflight, Sparse Arnoldi audit, MCWF ENAQT sweep, full `RoG-cwq`/`RoG-webqsp` equal-budget evaluation, and beam-cap scaling.
- `notebooks/DCQW_RAG_Stage3_Colab.ipynb` — Supervised `SubgraphRAG-DDE` / `InHouse-QGAT` training and zero-shot `2WikiMultihopQA` / `MuSiQue` transfer.
- `notebooks/DCQW_RAG_Stage4_Colab.ipynb` — Unified `vLLM` FP16 chat-templated QA for `Qwen/Qwen2.5-7B-Instruct` and `NousResearch/Meta-Llama-3.1-8B-Instruct`.

All benchmark datasets (`rmanluo/RoG-cwq`, `rmanluo/RoG-webqsp`, `framolfese/2WikiMultihopQA`, and `bdsaglam/musique`) are downloaded automatically from Hugging Face.

---

## Manuscripts

- **Single-Column (Springer LNCS, 20 pages):** [`paper/DCQW_RAG_SingleColumn_LNCS.pdf`](paper/DCQW_RAG_SingleColumn_LNCS.pdf) · LaTeX: [`paper_single_lncs/main.tex`](paper_single_lncs/main.tex)
- **Double-Column (IEEEtran, 12 pages):** [`paper/DCQW_RAG_DoubleColumn_IEEE.pdf`](paper/DCQW_RAG_DoubleColumn_IEEE.pdf) · LaTeX: [`paper_double_col/main.tex`](paper_double_col/main.tex)
- **Elsevier *Knowledge-Based Systems* (`elsarticle`, 25 pages):** [`paper/DCQW_RAG_Elsevier_KBS.pdf`](paper/DCQW_RAG_Elsevier_KBS.pdf) · LaTeX: [`paper_elsevier_kbs/main.tex`](paper_elsevier_kbs/main.tex) · [Cover Letter & Highlights](paper_elsevier_kbs/KBS_Cover_Letter_and_Highlights.md)

---

## Citation

```bibtex
@article{muthulingam2026dcqwrag,
  title   = {Dissipative Quantum Resolvent Walks for Multi-Hop Knowledge Graph Retrieval},
  author  = {Muthulingam, Gurusigaamani Ayyanar and Mahalingam M, Sankara and S, Dhanush and PeddaPeeraiah, N. and Reddy, P. Gurunath},
  year    = {2026},
  url     = {https://github.com/shoyo44/DCQW-RAG}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
