"""Run 60-query hyperparameter sensitivity sweep (mu_hub, eta_0, v_pot) and plot fig7_sensitivity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dcqw_rag.metrics import hub_dominance_mass, mrr_score, ndcg_at_k
from dcqw_rag.operators import DCQWConfig
from dcqw_rag.solvers import solve_krylov_resolvent
from experiments.run_synthetic_h1_h3 import build_planted_multihop_instance


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
PAPER_DIR = ROOT / "paper"


def eval_cfg(instances, cfg: DCQWConfig) -> tuple[float, float, float]:
    mrrs, ndcgs, hubs = [], [], []
    for subg, positives, seeds in instances:
        scores = solve_krylov_resolvent(subg, cfg)
        mrrs.append(mrr_score(scores, positives, exclude=seeds))
        ndcgs.append(ndcg_at_k(scores, positives, k=5, exclude=seeds))
        hubs.append(hub_dominance_mass(scores, subg, top_frac=0.1))
    return float(np.mean(mrrs)), float(np.mean(ndcgs)), float(np.mean(hubs))


def main() -> None:
    rng = np.random.default_rng(42)
    instances = []
    for q_idx in range(60):
        hops = 3 if q_idx % 2 == 0 else 4
        subg, positives = build_planted_multihop_instance(rng, n_nodes=56, target_hops=hops)
        seeds = set(np.nonzero(subg.seed_vec > 0)[0].tolist())
        instances.append((subg, positives, seeds))

    mu_vals = [0.0, 0.05, 0.10, 0.15, 0.25, 0.40, 0.60]
    eta_vals = [0.05, 0.10, 0.15, 0.20, 0.30, 0.45]
    vpot_vals = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]

    mu_res = []
    for mu in mu_vals:
        cfg = DCQWConfig(omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=1.5, beta=0.35, mu_hub=mu, d_0=1, lambda_0=0.0, query_gated=True)
        mrr, ndcg, hub = eval_cfg(instances, cfg)
        mu_res.append({"mu_hub": mu, "mrr": mrr, "ndcg5": ndcg, "hub10": hub})

    eta_res = []
    for eta in eta_vals:
        cfg = DCQWConfig(omega=0.0, eta_0=eta, theta_max=np.pi / 2.0, v_pot=1.5, beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.0, query_gated=True)
        mrr, ndcg, hub = eval_cfg(instances, cfg)
        eta_res.append({"eta_0": eta, "mrr": mrr, "ndcg5": ndcg, "hub10": hub})

    vpot_res = []
    for vp in vpot_vals:
        cfg = DCQWConfig(omega=0.0, eta_0=0.20, theta_max=np.pi / 2.0, v_pot=vp, beta=0.35, mu_hub=0.15, d_0=1, lambda_0=0.0, query_gated=True)
        mrr, ndcg, hub = eval_cfg(instances, cfg)
        vpot_res.append({"v_pot": vp, "mrr": mrr, "ndcg5": ndcg, "hub10": hub})

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "sensitivity_sweep.json").open("w", encoding="utf-8") as f:
        json.dump({"mu_hub": mu_res, "eta_0": eta_res, "v_pot": vpot_res}, f, indent=2)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "legend.fontsize": 7.6,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.65), dpi=300)

    # Panel (a): mu_hub sweep (MRR + Hub10% on twin axis)
    ax0 = axes[0]
    ax0.plot([r["mu_hub"] for r in mu_res], [r["mrr"] for r in mu_res], color="#0F766E", marker="o", lw=2.0, label="MRR")
    ax0.plot([r["mu_hub"] for r in mu_res], [r["ndcg5"] for r in mu_res], color="#14B8A6", marker="s", ls="--", lw=1.6, label="NDCG@5")
    ax0.axvline(0.15, color="#D97706", ls=":", lw=1.3, label="Default ($0.15$)")
    ax0.set_xlabel("Hub Damping $\\mu_{\\mathrm{hub}}$")
    ax0.set_ylabel("MRR / NDCG@5")
    ax0.set_title("(a) Hub-Damping Sensitivity ($\\mu_{\\mathrm{hub}}$)")
    ax0.set_ylim(0.84, 1.01)
    ax0.grid(alpha=0.25)
    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    ax0_r.plot([r["mu_hub"] for r in mu_res], [100 * r["hub10"] for r in mu_res], color="#DC2626", marker="^", ls="-.", lw=1.5, label="Hub10%")
    ax0_r.set_ylabel("Hub10% Mass (%)", color="#DC2626")
    ax0_r.tick_params(axis="y", colors="#DC2626")
    ax0_r.set_ylim(15, 35)
    h1, l1 = ax0.get_legend_handles_labels()
    h2, l2 = ax0_r.get_legend_handles_labels()
    ax0.legend(h1 + h2, l1 + l2, frameon=False, loc="lower left", ncol=2)

    # Panel (b): eta_0 sweep
    axes[1].plot([r["eta_0"] for r in eta_res], [r["mrr"] for r in eta_res], color="#0F766E", marker="o", lw=2.0, label="MRR")
    axes[1].plot([r["eta_0"] for r in eta_res], [r["ndcg5"] for r in eta_res], color="#14B8A6", marker="s", ls="--", lw=1.6, label="NDCG@5")
    axes[1].axvline(0.20, color="#D97706", ls=":", lw=1.3, label="Default ($0.20$)")
    axes[1].set_xlabel("Seed Reset Rate $\\eta_0$")
    axes[1].set_ylabel("MRR / NDCG@5")
    axes[1].set_title("(b) Reset-Rate Robustness ($\\eta_0$)")
    axes[1].set_ylim(0.84, 1.01)
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, loc="lower left")

    # Panel (c): v_pot sweep
    axes[2].plot([r["v_pot"] for r in vpot_res], [r["mrr"] for r in vpot_res], color="#0F766E", marker="o", lw=2.0, label="MRR")
    axes[2].plot([r["v_pot"] for r in vpot_res], [r["ndcg5"] for r in vpot_res], color="#14B8A6", marker="s", ls="--", lw=1.6, label="NDCG@5")
    axes[2].axvline(1.5, color="#D97706", ls=":", lw=1.3, label="Default ($1.5$)")
    axes[2].set_xlabel("Spatial-Search Potential $v_{\\mathrm{pot}}$")
    axes[2].set_ylabel("MRR / NDCG@5")
    axes[2].set_title("(c) Semantic Potential Sweep ($v_{\\mathrm{pot}}$)")
    axes[2].set_ylim(0.84, 1.01)
    axes[2].grid(alpha=0.25)
    axes[2].legend(frameon=False, loc="lower right")

    plt.tight_layout(pad=1.2)
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER_DIR / "fig7_sensitivity.pdf", bbox_inches="tight")
    fig.savefig(PAPER_DIR / "fig7_sensitivity.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved sensitivity_sweep.json and fig7_sensitivity.pdf/.png")


if __name__ == "__main__":
    main()
