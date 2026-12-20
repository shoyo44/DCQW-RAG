"""Generate publication-quality (300 DPI) vector PDF figures for DCQW_RAG_Q1_Manuscript."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
STAGE2_DIR = ROOT / "dcqw_stage2_results"
STAGE3_DIR = ROOT / "DCQW_RAG_Stage3"
STAGE4_DIR = ROOT / "dcqw_stage4_results"
PAPER_DIR = ROOT / "paper"


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_all_results() -> dict[str, dict]:
    return {
        "s2_cwq": _load_json(STAGE2_DIR / "stage2_cwq_val_and_test.json"),
        "s2_webqsp": _load_json(STAGE2_DIR / "stage2_webqsp_val_and_test.json"),
        "s2_mcwf": _load_json(STAGE2_DIR / "stage2_mcwf_audit.json"),
        "s2_sparse": _load_json(STAGE2_DIR / "stage2_sparse_audit.json"),
        "s2_beam": _load_json(STAGE2_DIR / "stage2_cwq_beam_caps.json"),
        "s3_cwq": _load_json(STAGE3_DIR / "stage3_cwq_neural_vs_dcqw.json"),
        "s3_webqsp": _load_json(STAGE3_DIR / "stage3_webqsp_transfer.json"),
        "s3_2wiki": _load_json(STAGE3_DIR / "stage3_2wiki_transfer.json"),
        "s3_musique": _load_json(STAGE3_DIR / "stage3_musique_transfer.json"),
        "s4_qwen": _load_json(STAGE4_DIR / "stage4_qa_qwen25_7b.json"),
        "s4_llama": _load_json(STAGE4_DIR / "stage4_qa_llama31_8b.json"),
        "cov": _load_json(RESULTS_DIR / "q1_coverage_scaling.json"),
        "hop": _load_json(RESULTS_DIR / "q1_hop_and_latency.json"),
    }


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.6,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "legend.fontsize": 7.4,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def plot_kgqa_comparison(data: dict[str, dict]) -> None:
    methods = [
        ("DCQW-Prized-PCST", "DCQW-PCST (Ours)"),
        ("PPR-Bidir-Prized-PCST", "PPR-PCST"),
        ("CTRW-Prized-PCST", "CTRW-PCST"),
        ("PCST-Cosine-TieBreak", "PCST+CosTie"),
        ("DCQW-Resolvent-GPU", "DCQW-Res (Ours)"),
        ("Query-Cond-CTRW-Tuned", "CTRW-Tuned"),
        ("Query-Cond-PPR-Bidir-Tuned", "PPR-Bidir-Tuned"),
        ("PCST-Fast-Exact", "PCST-Fast-Exact"),
        ("DCQW-NoReset", "DCQW-NoReset"),
    ]
    metrics = ["r1", "r5", "mrr", "ndcg5"]
    metric_labels = ["R@1", "R@5", "MRR", "NDCG@5"]
    colors = ["#0F766E", "#14B8A6", "#0284C7", "#D97706"]

    cwq_test = data["s2_cwq"]["test"]
    web_test = data["s2_webqsp"]["test"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.5), dpi=300, sharey=True)
    panels = [
        (axes[0], cwq_test["summary"],
         f"(a) Full CWQ ($N={cwq_test['evaluated_queries']}$): DCQW-Prized-PCST #1 Across Metrics"),
        (axes[1], web_test["summary"],
         f"(b) Full WebQSP ($N={web_test['evaluated_queries']}$): 1-Hop Regime Boundary"),
    ]

    x = np.arange(len(methods))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for ax, summary, title in panels:
        for m_key, m_lbl, col, off in zip(metrics, metric_labels, colors, offsets):
            vals = [summary[m][m_key] for m, _ in methods]
            bars = ax.bar(x + off, vals, width=w, color=col, label=m_lbl, alpha=0.92)
            bars[0].set_edgecolor("#134E4A")
            bars[0].set_linewidth(1.1)
            bars[4].set_edgecolor("#134E4A")
            bars[4].set_linewidth(0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in methods], rotation=26, ha="right")
        ax.set_title(title)
        ax.set_ylim(0.0, 0.55)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("Retrieval Score")
    axes[0].legend(frameon=False, ncol=4, loc="upper right")
    plt.tight_layout(pad=1.2)
    fig.savefig(PAPER_DIR / "fig4_kgqa_comparison.pdf", bbox_inches="tight")
    fig.savefig(PAPER_DIR / "fig4_kgqa_comparison.png", bbox_inches="tight")
    plt.close(fig)


def _fmt_p_holm(p: float) -> str:
    if p < 0.0001:
        return "p_H<0.0001"
    if p < 0.001:
        return "p_H<0.001"
    return f"p_H={p:.3f}".rstrip("0").rstrip(".")


def plot_bootstrap_forest(data: dict[str, dict]) -> None:
    cwq_test = data["s2_cwq"]["test"]
    web_test = data["s2_webqsp"]["test"]

    # Panel (a): CWQ comparisons (top: DCQW-Prized-PCST vs controls; bottom: DCQW-Resolvent-GPU vs walk controls)
    cwq_rows = [
        ("significance_vs_dcqw_prized_pcst", "PCST-Fast-Exact", "Prized-PCST vs. PCST-Fast-Exact"),
        ("significance_vs_dcqw_prized_pcst", "PCST-Proxy", "Prized-PCST vs. PCST-Proxy"),
        ("significance_vs_dcqw_prized_pcst", "PCST-Cosine-TieBreak", "Prized-PCST vs. PCST+CosTie"),
        ("significance_vs_dcqw_prized_pcst", "DCQW-Resolvent-GPU", "Prized-PCST vs. DCQW-Resolvent"),
        ("significance_vs_dcqw_prized_pcst", "CTRW-Prized-PCST", "Prized-PCST vs. CTRW-PCST"),
        ("significance_vs_dcqw_prized_pcst", "PPR-Bidir-Prized-PCST", "Prized-PCST vs. PPR-Bidir-PCST"),
        ("significance_vs_dcqw_resolvent", "Query-Cond-PPR-Bidir-Tuned", "Resolvent vs. PPR-Bidir-Tuned"),
        ("significance_vs_dcqw_resolvent", "Query-Cond-CTRW-Tuned", "Resolvent vs. CTRW-Tuned"),
        ("significance_vs_dcqw_resolvent", "Blind-Damped-DCQW", "Resolvent vs. Blind-Damped"),
        ("significance_vs_dcqw_resolvent", "DCQW-NoReset", "Resolvent vs. DCQW-NoReset"),
    ]
    web_rows = [
        ("significance_vs_dcqw_prized_pcst", "DCQW-Resolvent-GPU", "Prized-PCST vs. DCQW-Resolvent"),
        ("significance_vs_dcqw_prized_pcst", "PCST-Fast-Exact", "Prized-PCST vs. PCST-Fast-Exact"),
        ("significance_vs_dcqw_prized_pcst", "PPR-Bidir-Prized-PCST", "Prized-PCST vs. PPR-Bidir-PCST"),
        ("significance_vs_dcqw_prized_pcst", "CTRW-Prized-PCST", "Prized-PCST vs. CTRW-PCST"),
        ("significance_vs_dcqw_prized_pcst", "PCST-Cosine-TieBreak", "Prized-PCST vs. PCST+CosTie"),
        ("significance_vs_dcqw_prized_pcst", "PCST-Proxy", "Prized-PCST vs. PCST-Proxy"),
        ("significance_vs_dcqw_resolvent", "Query-Cond-PPR-Bidir-Tuned", "Resolvent vs. PPR-Bidir-Tuned"),
        ("significance_vs_dcqw_resolvent", "Query-Cond-CTRW-Tuned", "Resolvent vs. CTRW-Tuned"),
        ("significance_vs_dcqw_resolvent", "Blind-Damped-DCQW", "Resolvent vs. Blind-Damped"),
        ("significance_vs_dcqw_resolvent", "DCQW-NoReset", "Resolvent vs. DCQW-NoReset"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.7), dpi=300)
    panels = [
        (axes[0], cwq_test, cwq_rows,
         f"(a) Full CWQ ($N={cwq_test['evaluated_queries']}$, 2,000 Bootstrap Resamples)",
         (-0.025, 0.132)),
        (axes[1], web_test, web_rows,
         f"(b) Full WebQSP ($N={web_test['evaluated_queries']}$, 1-Hop Dominant Regime)",
         (-0.275, 0.145)),
    ]

    y = np.arange(len(cwq_rows))[::-1]
    for ax, tdata, rows, title, xlims in panels:
        ax.axvline(0.0, color="#64748B", ls="--", lw=1.1)
        ax.axhline(3.5, color="#CBD5E1", ls=":", lw=1.0)
        for yi, (fam, key, _) in zip(y, rows):
            st = tdata[fam][key]
            d = st["delta_mrr"]
            lo, hi = st["ci95"]
            ph = st["p_holm"]
            if ph < 0.05 and d > 0:
                col, txt_col, fw = "#0F766E", "#134E4A", "bold"
            elif ph < 0.05 and d < 0:
                col, txt_col, fw = "#B45309", "#92400E", "bold"
            else:
                col, txt_col, fw = "#64748B", "#475569", "normal"

            ax.errorbar(
                d, yi, xerr=[[d - lo], [hi - d]],
                fmt="o", color=col, ecolor=col, elinewidth=1.9, capsize=3.2, ms=4.8,
            )
            lbl_txt = f"{d:+.3f} ({_fmt_p_holm(ph)})"
            if d < 0 and hi < 0.02 and xlims[0] < -0.10:
                ax.text(
                    hi + 0.006, yi, lbl_txt,
                    va="center", ha="left", fontsize=7.2, color=txt_col, fontweight=fw,
                )
            else:
                ax.text(
                    hi + 0.004, yi, lbl_txt,
                    va="center", ha="left", fontsize=7.2, color=txt_col, fontweight=fw,
                )
        ax.set_yticks(y)
        ax.set_yticklabels([lbl for _, _, lbl in rows], fontsize=7.6)
        ax.set_xlabel("$\\Delta\\mathrm{MRR}$ (95% Paired Bootstrap CI, Holm-Corrected)")
        ax.set_title(title)
        ax.set_xlim(*xlims)
        ax.grid(axis="x", alpha=0.25)

    plt.tight_layout(pad=1.2)
    fig.savefig(PAPER_DIR / "fig5_bootstrap_forest.pdf", bbox_inches="tight")
    fig.savefig(PAPER_DIR / "fig5_bootstrap_forest.png", bbox_inches="tight")
    plt.close(fig)


def plot_diagnostics_pareto(data: dict[str, dict]) -> None:
    mcwf = data["s2_mcwf"]["sweep"]
    sparse = data["s2_sparse"]["summary_by_cap"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.3), dpi=300)

    # Panel (a): Fixed 512-trajectory MCWF ENAQT inverted-U curve
    w0 = next(r for r in mcwf if r["omega"] == 0.0)
    w1 = next(r for r in mcwf if r["omega"] == 1.0)
    lam0_rows = [w0] + sorted([r for r in mcwf if 0.0 < r["omega"] < 1.0 and r["lambda_0"] == 0.0], key=lambda r: r["omega"])
    lam02_rows = sorted([r for r in mcwf if 0.0 < r["omega"] < 1.0 and r["lambda_0"] == 0.02], key=lambda r: r["omega"])

    x_pos = np.array([0.0, 1.0, 2.0, 3.0, 4.2])
    x_lbls = ["0.00\n(DCQW)", "0.05", "0.10", "0.20", "1.00\n(PPR-Dir)"]

    mrr_l0 = [r["mrr"] for r in lam0_rows] + [w1["mrr"]]
    r5_l0 = [r["r5"] for r in lam0_rows] + [w1["r5"]]
    mrr_l02 = [w0["mrr"]] + [r["mrr"] for r in lam02_rows] + [w1["mrr"]]
    r5_l02 = [w0["r5"]] + [r["r5"] for r in lam02_rows] + [w1["r5"]]

    axes[0].plot(x_pos, mrr_l0, marker="o", lw=1.8, ls="--", color="#0284C7", label="MRR ($\\lambda_0=0.00$)")
    axes[0].plot(x_pos, mrr_l02, marker="D", lw=2.2, ls="-", color="#0F766E", label="MRR ($\\lambda_0=0.02$, Peak 0.2986)")
    axes[0].plot(x_pos, r5_l02, marker="s", lw=1.9, ls="-.", color="#D97706", label="R@5 ($\\lambda_0=0.02$, Peak 0.4042)")

    axes[0].annotate(
        "ENAQT Peak\nMRR=0.2986\nR@5=0.4042",
        (3.0, 0.2986), xytext=(2.45, 0.258),
        arrowprops=dict(arrowstyle="->", color="#134E4A", lw=1.1),
        fontsize=7.3, fontweight="bold", color="#134E4A", ha="center",
    )
    axes[0].annotate(
        "0.2465\n(Classical Collapse)",
        (4.2, w1["mrr"]), xytext=(3.82, 0.285),
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.0),
        fontsize=7.1, color="#475569", ha="center",
    )
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(x_lbls)
    axes[0].set_xlabel("Directed Lindblad Jump Weight $\\omega$ (512 Exact-Propagator MCWF Trajectories)")
    axes[0].set_ylabel("CWQ Retrieval Score ($N=120$)")
    axes[0].set_ylim(0.225, 0.428)
    axes[0].set_title("(a) Open-Quantum ENAQT Trade-Off ($\\omega=0 \\to 0.20 \\to 1$)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=7.2)
    axes[0].grid(True, alpha=0.25)

    # Panel (b): Restarted Sparse Arnoldi Krylov Exactness & L4 GPU Scaling
    caps_str = ["300", "600", "1000"]
    cap_vals = [300, 600, 1000]
    dense_ms = [sparse[c]["dense_ms"] for c in caps_str]
    sp128_ms = [sparse[c]["sparse_c128_ms"] for c in caps_str]
    sp64_ms = [sparse[c]["sparse_c64_ms"] for c in caps_str]

    axes[1].plot(cap_vals, dense_ms, marker="o", lw=2.2, color="#0F766E", label="Dense matrix_exp GPU (5.6x growth)")
    axes[1].plot(cap_vals, sp128_ms, marker="s", lw=2.0, ls="--", color="#0284C7", label="Sparse Arnoldi c128 GPU (1.16x growth)")
    axes[1].plot(cap_vals, sp64_ms, marker="^", lw=1.8, ls=":", color="#D97706", label="Sparse Arnoldi c64 GPU (1.13x growth)")

    for x0, y0 in zip(cap_vals, dense_ms):
        axes[1].annotate(f"{y0:.1f} ms", (x0, y0), xytext=(0, -13), textcoords="offset points",
                         ha="center", fontsize=7.3, fontweight="bold", color="#134E4A")
    for x0, y0 in zip(cap_vals, sp128_ms):
        axes[1].annotate(f"{y0:.0f} ms", (x0, y0), xytext=(0, 8), textcoords="offset points",
                         ha="center", fontsize=7.3, fontweight="bold", color="#0369A1")

    axes[1].text(
        0.04, 0.56,
        "Exact Parity Across All Caps (N=100, L4):\n"
        "• Top-20 Jaccard = 1.0000 | Kendall tau >= 0.999998\n"
        "• Max l2 error (c128) = 7.84e-12 (max_deg = 1,840)\n"
        "• Spectral bound <= 70.6 vs ||A||_1/inf = 1,400.0",
        transform=axes[1].transAxes,
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#0F766E", lw=0.8),
        color="#1E293B",
    )
    axes[1].set_yscale("log")
    axes[1].set_xticks(cap_vals)
    axes[1].set_xlabel("Subgraph Node Budget $n_q$ (NVIDIA L4 CUDA)")
    axes[1].set_ylabel("Per-Query Solver Latency (ms, log scale)")
    axes[1].set_ylim(20, 9000)
    axes[1].set_title("(b) Sparse Arnoldi Exactness & L4 Scaling Audit")
    axes[1].legend(frameon=False, loc="lower right", fontsize=7.1)
    axes[1].grid(True, which="both", alpha=0.22)

    plt.tight_layout(pad=1.2)
    fig.savefig(PAPER_DIR / "fig6_diagnostics_pareto.pdf", bbox_inches="tight")
    fig.savefig(PAPER_DIR / "fig6_diagnostics_pareto.png", bbox_inches="tight")
    plt.close(fig)


def plot_coverage_and_hops(data: dict[str, dict]) -> None:
    cov = data["cov"]
    hop = data["hop"]
    beam = data["s2_beam"]["caps"]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.2), dpi=300)
    caps = ["300", "600", "1000"]
    cap_x = [300, 600, 1000]

    # Panel (a): Gold-answer coverage (%) vs Subgraph Cap n_q
    cwq_cov = [100.0 * cov["cwq"]["caps"][c]["coverage"] for c in caps]
    web_cov = [100.0 * cov["webqsp"]["caps"][c]["coverage"] for c in caps]
    axes[0].plot(cap_x, cwq_cov, marker="o", lw=2.2, color="#0F766E", label="RoG-CWQ (3,531)")
    axes[0].plot(cap_x, web_cov, marker="s", lw=2.2, color="#0284C7", label="RoG-WebQSP (1,628)")
    for x0, y0 in zip(cap_x, cwq_cov):
        axes[0].annotate(f"{y0:.1f}%", (x0, y0), xytext=(0, 7), textcoords="offset points",
                         ha="center", fontsize=7.5, color="#134E4A", fontweight="bold")
    for x0, y0 in zip(cap_x, web_cov):
        axes[0].annotate(f"{y0:.1f}%", (x0, y0), xytext=(0, 7), textcoords="offset points",
                         ha="center", fontsize=7.5, color="#0369A1", fontweight="bold")
    axes[0].set_xticks(cap_x)
    axes[0].set_ylim(40, 79)
    axes[0].set_xlabel("Subgraph Node Budget $n_q$")
    axes[0].set_ylabel("In-Subgraph Gold Coverage (%)")
    axes[0].set_title("(a) Beam-Pruned Coverage Scaling")
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].grid(True, alpha=0.25)

    # Panel (b): CWQ MRR across n_q in {300, 600, 1000} integrating Stage 2 hybrids + QAFD/HippoRAG2
    m_specs = [
        ("s2_beam", "DCQW-Resolvent-GPU", "DCQW-Resolvent", "#0F766E", "o", "-"),
        ("s2_beam", "DCQW-Prized-PCST", "DCQW-Prized-PCST", "#14B8A6", "D", "-"),
        ("s2_beam", "PCST-Cosine-TieBreak", "PCST+CosTie", "#D97706", "^", ":"),
        ("s2_beam", "CTRW-Prized-PCST", "CTRW-Prized-PCST", "#0284C7", "s", "--"),
        ("cov", "QAFD-RAG", "QAFD-RAG", "#7C3AED", "d", "-."),
        ("cov", "HippoRAG2-PPR", "HippoRAG2-PPR", "#64748B", "v", "--"),
        ("s2_beam", "PCST-Fast-Exact", "PCST-Fast-Exact", "#94A3B8", "P", ":"),
    ]
    for src, m_key, lbl, col, mk, ls in m_specs:
        if src == "s2_beam":
            ys = [beam[c]["summary"][m_key]["mrr"] for c in caps]
        else:
            ys = [cov["cwq"]["caps"][c]["summary"][m_key]["mrr"] for c in caps]
        axes[1].plot(cap_x, ys, marker=mk, ls=ls, lw=1.9 if "DCQW" in m_key else 1.4,
                     color=col, label=lbl)
    axes[1].set_xticks(cap_x)
    axes[1].set_ylim(0.125, 0.258)
    axes[1].set_xlabel("Subgraph Node Budget $n_q$")
    axes[1].set_ylabel("CWQ In-Subgraph MRR")
    axes[1].set_title("(b) CWQ Retrieval MRR vs. $n_q$ Cap")
    axes[1].legend(frameon=False, loc="upper right", ncol=2, fontsize=6.5)
    axes[1].grid(True, alpha=0.25)

    # Panel (c): CWQ Hop-Stratified MRR (cap=300)
    h300 = hop["cwq"]["hops"]["300"]
    hop_keys = ["1hop", "2hop", "3hop"]
    hop_lbls = [
        f"1-hop\n(n={h300['1hop']['count']})",
        f"2-hop\n(n={h300['2hop']['count']})",
        f"3-hop\n(n={h300['3hop']['count']})",
    ]
    bar_methods = [
        ("DCQW-Resolvent-GPU", "DCQW-GPU", "#0F766E"),
        ("Query-Cond-CTRW-Tuned", "CTRW-Tuned", "#0284C7"),
        ("QAFD-RAG", "QAFD-RAG", "#7C3AED"),
        ("HippoRAG2-PPR", "HippoRAG2-PPR", "#64748B"),
        ("Query-Cond-PPR-Bidir-GPU", "PPR-Bidir-GPU", "#94A3B8"),
        ("PCST-Proxy", "PCST-Proxy", "#D97706"),
    ]
    hx = np.arange(len(hop_keys))
    bw = 0.13
    for i, (m_key, lbl, col) in enumerate(bar_methods):
        off = (i - (len(bar_methods) - 1) / 2.0) * bw
        vals = [h300[hk]["methods"][m_key]["mrr"] for hk in hop_keys]
        axes[2].bar(hx + off, vals, width=bw, color=col, label=lbl, alpha=0.92)
    axes[2].set_xticks(hx)
    axes[2].set_xticklabels(hop_lbls)
    axes[2].set_ylim(0.0, 0.32)
    axes[2].set_ylabel("CWQ Stratified MRR")
    axes[2].set_title("(c) CWQ Hop-Stratified MRR ($n_q=300$)")
    axes[2].legend(frameon=False, loc="upper right", ncol=2, fontsize=6.7)
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout(pad=1.1)
    fig.savefig(PAPER_DIR / "fig8_coverage_and_hops.pdf", bbox_inches="tight")
    fig.savefig(PAPER_DIR / "fig8_coverage_and_hops.png", bbox_inches="tight")
    plt.close(fig)


def plot_crosskg_and_qa(data: dict[str, dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.5), dpi=300)

    # Panel (a): In-domain CWQ vs Zero-Shot Cross-KG Transfer MRR
    benchmarks = [
        ("s3_cwq", "CWQ\n(In-Domain)"),
        ("s3_webqsp", "WebQSP\n(1-Hop)"),
        ("s3_2wiki", "2Wiki\n(Zero-Shot)"),
        ("s3_musique", "MuSiQue\n(Zero-Shot)"),
    ]
    s3_methods = [
        ("DCQW-Resolvent-GPU", "DCQW-Resolvent (Ours)", "#0F766E"),
        ("DCQW-NoGate", "DCQW-NoGate", "#14B8A6"),
        ("DCQW-Prized-PCST", "DCQW-Prized-PCST", "#0D9488"),
        ("Query-Cond-CTRW-Tuned", "CTRW-Tuned", "#0284C7"),
        ("Plain-Cosine", "Plain Cosine", "#94A3B8"),
        ("SubgraphRAG-DDE-Supervised", "SubgraphRAG-DDE (CWQ-Sup.)", "#D97706"),
        ("InHouse-QGAT-Supervised", "InHouse-QGAT (CWQ-Sup.)", "#B91C1C"),
    ]
    bx = np.arange(len(benchmarks))
    bw = 0.115
    for i, (m_key, lbl, col) in enumerate(s3_methods):
        off = (i - (len(s3_methods) - 1) / 2.0) * bw
        vals = [data[bkey]["summary"][m_key]["mrr"] for bkey, _ in benchmarks]
        axes[0].bar(bx + off, vals, width=bw, color=col, label=lbl, alpha=0.92)
    axes[0].set_xticks(bx)
    axes[0].set_xticklabels([lbl for _, lbl in benchmarks])
    axes[0].set_ylim(0.0, 0.72)
    axes[0].set_ylabel("Retrieval Mean Reciprocal Rank (MRR)")
    axes[0].set_title("(a) In-Domain vs. Zero-Shot Cross-KG Transfer")
    axes[0].legend(frameon=False, loc="upper left", ncol=2, fontsize=6.7)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel (b): Stage 4 vLLM Single-Backend CWQ Downstream QA (Hit@1)
    qa_arms = [
        ("Closed-Book", "Closed-Book"),
        ("PCST-Fast-Exact", "PCST-Fast-Exact"),
        ("Query-Cond-CTRW-Tuned", "CTRW-Tuned"),
        ("Query-Cond-PPR-Bidir-Tuned", "PPR-Bidir-Tuned"),
        ("DCQW-Resolvent-GPU", "DCQW-Res (Ours)"),
        ("CTRW-Prized-PCST", "CTRW-PCST"),
        ("PCST-Proxy", "PCST-Proxy"),
        ("PCST-Cosine-TieBreak", "PCST+CosTie"),
        ("PPR-Bidir-Prized-PCST", "PPR-PCST"),
        ("DCQW-Prized-PCST", "DCQW-PCST (#1 Graph)"),
        ("Plain-Cosine", "Plain Cosine (+44% toks)"),
    ]
    qwen_sum = data["s4_qwen"]["datasets"]["cwq"]["summary"]
    llama_sum = data["s4_llama"]["datasets"]["cwq"]["summary"]
    qx = np.arange(len(qa_arms))
    h = 0.36
    q_vals = [qwen_sum[k]["hit1"] for k, _ in qa_arms]
    l_vals = [llama_sum[k]["hit1"] for k, _ in qa_arms]

    b1 = axes[1].barh(qx + h / 2, q_vals, height=h, color="#0F766E", label="Qwen2.5-7B-Instruct (vLLM)")
    b2 = axes[1].barh(qx - h / 2, l_vals, height=h, color="#0284C7", label="Llama-3.1-8B-Instruct (vLLM)")
    b1[9].set_edgecolor("#134E4A")
    b1[9].set_linewidth(1.1)
    b2[9].set_edgecolor("#0369A1")
    b2[9].set_linewidth(1.1)

    for yi, qv, lv in zip(qx, q_vals, l_vals):
        axes[1].text(max(qv, lv) + 0.008, yi, f"{qv:.3f} / {lv:.3f}",
                     va="center", fontsize=6.9, color="#1E293B",
                     fontweight="bold" if yi == 9 else "normal")

    axes[1].set_yticks(qx)
    axes[1].set_yticklabels([lbl for _, lbl in qa_arms], fontsize=7.5)
    axes[1].set_xlim(0.0, 0.62)
    axes[1].set_xlabel("Full CWQ In-Subgraph Hit@1 ($N=1{,}851$)")
    axes[1].set_title("(b) Single-Backend vLLM Downstream QA (Chat-Templated)")
    axes[1].legend(frameon=False, loc="lower right", fontsize=7.3)
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout(pad=1.2)
    fig.savefig(PAPER_DIR / "fig9_crosskg_and_qa.pdf", bbox_inches="tight")
    fig.savefig(PAPER_DIR / "fig9_crosskg_and_qa.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    data = load_all_results()
    plot_kgqa_comparison(data)
    plot_bootstrap_forest(data)
    plot_diagnostics_pareto(data)
    plot_coverage_and_hops(data)
    plot_crosskg_and_qa(data)
    print("Generated fig4, fig5, fig6, fig8, fig9 in", PAPER_DIR)


if __name__ == "__main__":
    main()
