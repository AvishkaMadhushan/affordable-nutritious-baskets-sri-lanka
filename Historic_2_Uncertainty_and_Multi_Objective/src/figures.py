"""
h3_figures.py - figures for the historic reproduction, drawn only from the CSVs in outputs/.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hcommon import OUT, FIG

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})


def fig3_robust():
    p = pd.read_csv(OUT / "h2_robust" / "price_of_robustness.csv")
    s = pd.read_csv(OUT / "h2_robust" / "backtest_summary.csv")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for mth, g in p.groupby("plan_month"):
        ax[0].plot(g.Gamma, 100 * (g.robust_bound_LKR_day / g.robust_bound_LKR_day.iloc[0] - 1), "o-", label=mth)
        ax[1].plot(g.Gamma, g.P_cost_gt_bound_bootstrap, "o-", label=mth)
    g0 = p[p.plan_month == p.plan_month.iloc[0]]
    ax[1].plot(g0.Gamma, g0.BS_apriori_bound, "k--", label="Bertsimas-Sim bound exp(-G^2/2n)")
    ax[0].set_xlabel("Gamma (budget of uncertainty)"); ax[0].set_ylabel("cost bound above nominal, %")
    ax[0].set_title("H2a  Price of robustness"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("Gamma"); ax[1].set_ylabel("P(next-quarter cost > bound)"); ax[1].legend(fontsize=6)
    ax[1].set_title("Bootstrap violation probability")
    for per, g in s.groupby("period"):
        ax[2].plot(g.Gamma, g["bound_broken_%"], "o-", label=f"bound broken, {per}")
        ax[2].plot(g.Gamma, g["mean_regret_%"], "s--", label=f"regret %, {per}")
    ax[2].set_xlabel("Gamma"); ax[2].set_ylabel("%"); ax[2].legend(fontsize=6)
    ax[2].set_title("Backtest on real prices 2016-2025")
    fig.tight_layout(); fig.savefig(FIG / "fig3_robust.png"); plt.close(fig)


def fig4_chance():
    r = pd.read_csv(OUT / "h2_chance" / "chance_constrained_results.csv")
    a = r[r.scope == "all minimum nutrients"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(a.alpha, a.cost_LKR_day, "o-")
    ax[0].set_xlabel("alpha (required probability per nutrient)"); ax[0].set_ylabel("LKR/day")
    ax[0].set_title("H2b  Cost of chance constraints (2025-09)")
    ax[1].plot(a.alpha, a.MC_min_P_single_nutrient, "o-", label="weakest single nutrient")
    ax[1].plot(a.alpha, a.MC_P_all_requirements_met, "s-", label="all requirements jointly")
    ax[1].plot([0.5, 1], [0.5, 1], "k:", lw=0.8)
    ax[1].set_xlabel("alpha"); ax[1].set_ylabel("Monte Carlo probability met"); ax[1].legend(fontsize=7)
    ax[1].set_title("Achieved reliability")
    fig.tight_layout(); fig.savefig(FIG / "fig4_chance.png"); plt.close(fig)


def fig5_pareto():
    f = pd.read_csv(OUT / "h2_pareto" / "pareto_fronts.csv")
    months = sorted(f.month.unique())
    fig, ax = plt.subplots(1, len(months), figsize=(11, 3.8))
    for k, mth in enumerate(months):
        g = f[f.month == mth]
        n = g[g.method == "NSGA-II seed 1"]
        ax[k].scatter(n.cost, 100 * n.mean_shortfall, s=8, c="tab:orange", label="NSGA-II (seed 1)")
        e = g[g.method == "AUGMECON"].sort_values("cost")
        ax[k].plot(e.cost, 100 * e.mean_shortfall, "-", c="tab:blue", label="AUGMECON (exact)")
        w = g[g.method == "weighted sum"].drop_duplicates(["cost", "mean_shortfall"])
        ax[k].scatter(w.cost, 100 * w.mean_shortfall, s=14, marker="x", c="k", label="weighted sum")
        ax[k].set_xlabel("basket cost, LKR/day"); ax[k].set_ylabel("mean nutrient shortfall, %")
        ax[k].set_title(f"H2c  Cost-nutrition Pareto front, {mth}"); ax[k].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig5_pareto.png"); plt.close(fig)

if __name__ == "__main__":
    fig3_robust()
    fig4_chance()
    fig5_pareto()
    print("figures written to", FIG)
