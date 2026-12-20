# Knowledge-Based Systems (Elsevier) Submission Materials

## 1. Research Highlights (Strictly <= 85 Characters Each)

- Training-free GKSL quantum-walk operator unifies coherent walks and Classical PPR.
- Proves unconditional uniqueness, exponential mixing, and O(n_q) renewal evaluation.
- Sparse Arnoldi hits 1.0000 top-20 Jaccard and max l2 <= 7.84e-12 on degree-1840 hubs.
- DCQW-Prized-PCST ranks #1 among training-free graph retrievers on CWQ (MRR 0.2806).
- Zero-shot DCQW beats CWQ-trained GNNs on 2Wiki and MuSiQue (+4.7% to +14.7% MRR).

---

## 2. Cover Letter

**Date:** December 20, 2026

**To:**  
Editor-in-Chief  
*Knowledge-Based Systems* (Elsevier)

**Subject:** Submission of Original Research Article: *"Dissipative Quantum Resolvent Walks for Multi-Hop Knowledge Graph Retrieval"*

Dear Editor,

We are pleased to submit our original research manuscript titled **"Dissipative Quantum Resolvent Walks for Multi-Hop Knowledge Graph Retrieval"** for consideration as a full research article in *Knowledge-Based Systems*.

Multi-hop Graph Retrieval-Augmented Generation (Graph RAG) over Knowledge Graphs (KGs) suffers from hub absorption, rank degeneracy, and multi-hop signal dilution under classical Personalized PageRank (PPR), whereas unitary quantum walks oscillate without converging. Our work introduces **DCQW-RAG**, a training-free, open-quantum operator framework grounded in a four-term GKSL/Lindblad master equation that couples a query-conditioned Hermitian Complex Unit Gain Graph Hamiltonian with continuous-time seed reset and query-gated hop and hub damping.

Key contributions and findings aligned with the scope of *Knowledge-Based Systems* include:

1. **Formal Theory & Exact Unification:** We prove unconditional uniqueness, a Quantum Resolvent Identity, and exponential mixing ($\|\rho(t)-\rho_\infty\|_1 \le 2e^{-\eta_0 t}$) on arbitrary directed or disconnected graphs, exact reduction to Classical PPR at $\omega = 1$, directed-cycle symmetry breaking for $\omega > 0$, and an exact $O(n_q)$-memory renewal evaluation at $\omega = \lambda_0 = 0$.
2. **Exact-Propagator Open-Quantum Audit & Sparse Krylov Scaling:** Fixed 512-trajectory Gillespie MCWF unraveling reveals an observed ENAQT peak within the tested $\omega \le 0.20$ grid ($\mathrm{MRR}=0.2986$ at $\omega=0.20,\lambda_0=0.02$ vs.\ $0.2897$ at $\omega=0$ and $0.2465$ at $\omega=1$). Restarted Sparse Arnoldi matches dense exact CUDA `matrix_exp` within $\max\ell_2 \le 7.84\times 10^{-12}$ and $1.0000$ top-20 Jaccard on hubs up to degree $1{,}840$, with $1.16\times$ vs.\ $5.58\times$ runtime growth from $n_q=300$ to $1{,}000$.
3. **Equal-Budget Full-Split Evaluation & Honest Regime Boundaries:** Across full `RoG-cwq` ($1{,}851/3{,}531$) and `RoG-webqsp` ($1{,}081/1{,}628$) splits with leakage-free 9-point validation tuning, `DCQW-Prized-PCST` ranks #1 among all training-free graph retrievers on multi-hop CWQ ($\mathrm{MRR}=0.2806$, $+5.0\text{--}6.2\%$ R@20 over classical walk-prized controls) and #1 among graph-path retrievers under unified single-backend `vLLM` QA across `Qwen2.5-7B-Instruct` ($0.4279$ Hit@1) and `Llama-3.1-8B-Instruct` ($0.4160$ Hit@1). Zero-shot on non-Freebase `2WikiMultihopQA` and `MuSiQue`, training-free DCQW outperforms CWQ-supervised GNNs by $+4.7\%\text{--}14.7\%$ MRR ($p_{\mathrm{Holm}} \le 0.0045$). We transparently report where simpler methods excel (classical walks on hub-free document graphs, PCST on 1-hop WebQSP, and flat triples at $+44\%$ prompt tokens).
4. **Full Reproducibility:** All solver code, unit tests (`16/16` passing), evaluation scripts, preserved JSON outputs, validation-split IDs, and LaTeX sources are publicly available under the MIT License at **https://github.com/shoyo44/DCQW-RAG**.

This manuscript is original, has not been published previously, and is not under consideration for publication elsewhere. All authors have read and approved the final manuscript and declare no competing financial or non-financial interests. No external funding was received for this work.

Thank you for your time and consideration.

Sincerely,

**Gurusigaamani Ayyanar Muthulingam** *(Corresponding Author)*  
Department of Computer Science and Engineering  
Kalasalingam Academy of Research and Education  
Anand Nagar, Krishnankovil, 626126, Tamilnadu, India  
E-mail: `gurusigaamani@klu.ac.in`

On behalf of all co-authors: Sankara Mahalingam M, Dhanush S, N. PeddaPeeraiah, and P. Gurunath Reddy.

---

## 3. Declaration of Generative AI and AI-assisted technologies in the writing process

During the preparation of this work, the authors used AI-assisted language tools solely to improve readability and phrasing. After using these tools, the authors reviewed and edited the content carefully and take full responsibility for the mathematical formulation, implementation, experiments, and final published article.
