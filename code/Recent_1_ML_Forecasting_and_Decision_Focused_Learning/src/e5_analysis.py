"""
E5 - Combines E1-E4 into the Development 1 comparison:
  * regret of predict-then-optimise with every E1 forecaster (LSTM, trees, ARIMA, naive ...)
  * vs. the DFL-trained linear models of E3
  * figures + RESULTS.md (all numbers are read from the CSVs produced by the experiments).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import OUT
from basket import BasketLP, basket_prices, basket_table

FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})


def pto_regret_from_e1(lp, P):
    f = OUT / "forecasting" / "test_predictions.csv"
    if not f.exists():
        return None, None
    pr = pd.read_csv(f, parse_dates=["month"])
    bt = basket_table().set_index("food")
    rows, monthly = [], []
    for model, g in pr.groupby("model"):
        piv = g.pivot(index="month", columns="food", values="y_pred")[bt.index]
        kg = pd.DataFrame({f: bt.loc[f, "kg_per_unit"] for f in bt.index}, index=piv.index)
        kg.loc[(kg.index >= "2024-01-01") & (kg.index <= "2024-12-01"), "Milk powder"] = 1.0
        chat = piv / kg
        regs, rels, apes = [], [], []
        for t in chat.index:
            c = P.loc[t, bt.index].values
            xs = lp.solve(c); opt = c @ xs
            xh = lp.solve(np.maximum(chat.loc[t].values, 1e-6))
            r = c @ xh - opt
            regs.append(r); rels.append(r / opt)
            apes.append(np.mean(np.abs(chat.loc[t].values - c) / c))
            monthly.append({"method": f"PtO: {model}", "month": t, "rel_regret_%": r / opt * 100,
                            "abs_regret_LKR_day": r, "optimal_cost_LKR_day": opt})
        rows.append({"method": f"PtO: {model}", "family": "Predict-then-optimise (E1 forecaster)",
                     "rel_regret_mean": np.mean(rels) * 100, "rel_regret_sd": 0.0,
                     "abs_regret_LKR_day": np.mean(regs), "MAPE_mean": np.mean(apes) * 100})
    return pd.DataFrame(rows), pd.DataFrame(monthly)


def main():
    lp = BasketLP(); P = basket_prices(); bt = basket_table()
    md = ["# Development 1 - results (auto-generated from outputs/*.csv)\n"]

    # ---------------- Figure 1: least-cost basket cost series
    cost = pd.Series({t: lp.cost(P.loc[t].values, lp.solve(P.loc[t].values)) for t in P.index})
    cost.to_csv(OUT / "basket" / "optimal_basket_cost_monthly.csv", header=["LKR_per_adult_day"])
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(cost.index, cost.values, color="k")
    for (a, b, c, l) in [("2014-02", "2021-12", "tab:blue", "train"), ("2022-01", "2022-12", "tab:orange", "validation"),
                         ("2023-01", "2025-09", "tab:green", "test")]:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=c, alpha=0.12, label=l)
    ax.set_ylabel("LKR / adult / day"); ax.set_title("Least-cost nutritious basket (33 Sri Lankan foods, perfect-information optimum)")
    ax.legend(loc="upper left"); fig.tight_layout(); fig.savefig(FIG / "fig1_optimal_basket_cost.png"); plt.close(fig)
    yearly = cost.groupby(cost.index.year).mean().round(1)
    md += ["## Least-cost basket (perfect information)\n", "Mean cost per adult per day, LKR:\n",
           yearly.to_frame("LKR/day").to_markdown(), "\n"]

    # ---------------- E1 forecasting
    f = OUT / "forecasting" / "summary_by_model.csv"
    if f.exists():
        s = pd.read_csv(f, index_col=0)
        md += ["## E1 - monthly price forecasting, test 2023-01..2025-09 (33 foods, one-step-ahead)\n",
               s.round(2).to_markdown(), "\n"]
        met = pd.read_csv(OUT / "forecasting" / "metrics_by_food_model.csv")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        s["MAPE_mean"].sort_values().plot.barh(ax=ax, color="tab:blue")
        ax.set_xlabel("mean MAPE over 33 foods (%)"); ax.set_title("E1: forecast error by model (test 2023-25)")
        fig.tight_layout(); fig.savefig(FIG / "fig2_e1_mape_by_model.png"); plt.close(fig)
        hm = met.pivot(index="food", columns="model", values="MAPE")
        fig, ax = plt.subplots(figsize=(9, 9))
        im = ax.imshow(hm.values, cmap="viridis_r", aspect="auto", vmax=np.nanpercentile(hm.values, 95))
        ax.set_xticks(range(hm.shape[1])); ax.set_xticklabels(hm.columns, rotation=60, ha="right")
        ax.set_yticks(range(hm.shape[0])); ax.set_yticklabels(hm.index)
        for i in range(hm.shape[0]):
            for j in range(hm.shape[1]):
                ax.text(j, i, f"{hm.values[i, j]:.1f}", ha="center", va="center", fontsize=6, color="w")
        fig.colorbar(im, ax=ax, label="MAPE %"); ax.set_title("E1: MAPE per food and model"); ax.grid(False)
        fig.tight_layout(); fig.savefig(FIG / "fig3_e1_mape_heatmap.png"); plt.close(fig)
        pr = pd.read_csv(OUT / "forecasting" / "test_predictions.csv", parse_dates=["month"])
        show = ["Rice kekulu white", "Dhal (red lentil)", "Eggs", "Carrot"]
        mods = ["Naive (last value)", "LSTM (repo, multivariate)", "LSTM (univariate, Zhang-style)", "LightGBM", "ARIMA(1,1,1)"]
        fig, axs = plt.subplots(2, 2, figsize=(10, 6))
        for ax, food in zip(axs.ravel(), show):
            g = pr[pr.food == food]
            yt = g[g.model == mods[0]].set_index("month").y_true
            ax.plot(yt.index, yt.values, "k-", lw=2, label="actual")
            for mname in mods:
                gg = g[g.model == mname].set_index("month")
                ax.plot(gg.index, gg.y_pred, lw=1, label=mname)
            ax.set_title(food)
        axs[0, 0].legend(fontsize=6); fig.suptitle("E1: one-step-ahead test forecasts (LKR per CCPI unit)")
        fig.tight_layout(); fig.savefig(FIG / "fig4_e1_example_forecasts.png"); plt.close(fig)
        lk = pd.read_csv(OUT / "forecasting" / "leakage_comparison.csv")
        lks = lk.groupby("model")[["MAPE_repo_features_leaky", "MAPE_shifted_no_leak", "R2_repo_features_leaky",
                                   "R2_shifted_no_leak"]].median().round(3)
        md += ["### Target leakage in the original repo features (median over 33 foods)\n", lks.to_markdown(), "\n"]
        fig, ax = plt.subplots(figsize=(6, 3))
        lks[["MAPE_repo_features_leaky", "MAPE_shifted_no_leak"]].plot.bar(ax=ax, rot=0)
        ax.set_ylabel("median MAPE %"); ax.set_title("Repo features leak y_t: inflated accuracy")
        fig.tight_layout(); fig.savefig(FIG / "fig5_leakage.png"); plt.close(fig)

    # ---------------- E2 Ranaweera
    f = OUT / "vegetables" / "ranaweera_replication_metrics.csv"
    if f.exists():
        r = pd.read_csv(f)
        best = pd.read_csv(OUT / "vegetables" / "best_model_per_crop.csv")
        md += ["## E2 - Ranaweera et al. (2023) replication on HARTI weekly prices\n",
               "Best model (lowest RRSE) per crop / feature set / protocol:\n", best.round(2).to_markdown(index=False), "\n"]
        tab = r.pivot_table(index=["features", "protocol", "model"], columns="crop", values="RRSE_%").round(1)
        md += ["RRSE % (lower is better; 100 % = predicting the training mean):\n", tab.to_markdown(), "\n"]
        fig, axs = plt.subplots(2, 2, figsize=(11, 6), sharey=False)
        for ax, ((fs, prot), g) in zip(axs.ravel(), r.groupby(["features", "protocol"])):
            g.pivot(index="model", columns="crop", values="RRSE_%").plot.bar(ax=ax, rot=30, legend=False)
            ax.set_title(f"{fs} | {prot}", fontsize=8); ax.set_ylabel("RRSE %"); ax.axhline(100, color="k", lw=0.8, ls="--")
            ax.tick_params(axis="x", labelsize=7)
        axs[0, 0].legend(fontsize=7); fig.suptitle("E2: Ranaweera et al. replication (RRSE per model and crop)")
        fig.tight_layout(); fig.savefig(FIG / "fig6_e2_ranaweera_rrse.png"); plt.close(fig)

    # ---------------- E3 + PtO regret comparison
    pto, pto_monthly = pto_regret_from_e1(lp, P)
    f = OUT / "dfl" / "dfl_summary.csv"
    if f.exists():
        d = pd.read_csv(f)
        dt = d[d.split == "test"].copy()
        dt["family"] = np.where(dt.method.isin(["MSE"]), "Predict-then-optimise (linear, MSE)",
                                np.where(dt.method.str.startswith("Naive"), "Naive", "Decision-focused learning (linear)"))
        dt["method"] = dt.method.replace({"MSE": "PtO: Linear (MSE)"})
        comp = pd.concat([dt[["method", "family", "rel_regret_mean", "rel_regret_sd", "abs_regret_LKR_day", "MAPE_mean"]],
                          pto if pto is not None else None], ignore_index=True)
        comp = comp.sort_values("rel_regret_mean")
        comp.to_csv(OUT / "dfl" / "regret_comparison_test.csv", index=False)
        md += ["## E3 - Decision quality on the basket LP, test 2023-01..2025-09\n",
               "Relative regret = (cost of basket chosen with forecasts - optimal cost) / optimal cost, at true prices. "
               "DFL rows: mean (sd) over 3 seeds.\n", comp.round(3).to_markdown(index=False), "\n"]
        dv = d[d.split == "val"][["method", "rel_regret_mean", "rel_regret_sd", "MAPE_mean"]]
        md += ["Validation year 2022 (crisis, used for model selection):\n", dv.round(3).to_markdown(index=False), "\n"]
        colors = {"Decision-focused learning (linear)": "tab:green", "Predict-then-optimise (linear, MSE)": "tab:blue",
                  "Predict-then-optimise (E1 forecaster)": "tab:gray", "Naive": "tab:red"}
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(comp.method, comp.rel_regret_mean, xerr=comp.rel_regret_sd.fillna(0),
                color=[colors.get(f, "k") for f in comp.family])
        ax.invert_yaxis(); ax.set_xlabel("mean relative regret on test (%)")
        ax.set_title("E3: decision regret - PtO forecasters vs decision-focused learning")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=c, label=l) for l, c in colors.items()], fontsize=7, loc="lower right")
        fig.tight_layout(); fig.savefig(FIG / "fig7_regret_comparison.png"); plt.close(fig)
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for _, rr in comp.iterrows():
            ax.scatter(rr.MAPE_mean, rr.rel_regret_mean, color=colors.get(rr.family, "k"))
            ax.annotate(rr.method.replace("PtO: ", ""), (rr.MAPE_mean, rr.rel_regret_mean), fontsize=6)
        ax.set_xlabel("price forecast MAPE (%)"); ax.set_ylabel("relative regret (%)")
        ax.set_title("Accuracy vs decision quality (test 2023-25)")
        fig.tight_layout(); fig.savefig(FIG / "fig8_mape_vs_regret.png"); plt.close(fig)
        m = pd.read_csv(OUT / "dfl" / "dfl_test_monthly_regret.csv", parse_dates=["month"])
        m = m.groupby(["method", "month"])["rel_regret_%"].mean().reset_index()
        if pto_monthly is not None:
            m = pd.concat([m, pto_monthly[["method", "month", "rel_regret_%"]]])
        fig, ax = plt.subplots(figsize=(9, 3.5))
        for meth in ["Naive (last month, theta=0)", "MSE", "SPO+", "DBB", "FY", "PtO: LSTM (repo, multivariate)", "PtO: LightGBM"]:
            g = m[m.method == meth]
            if len(g):
                ax.plot(g.month, g["rel_regret_%"], lw=1.2, label=meth.replace("MSE", "PtO: Linear (MSE)"))
        ax.set_ylabel("relative regret %"); ax.legend(fontsize=6, ncol=2); ax.set_title("E3: monthly regret on test")
        fig.tight_layout(); fig.savefig(FIG / "fig9_monthly_regret.png"); plt.close(fig)
        lc = pd.read_csv(OUT / "dfl" / "dfl_learning_curves.csv")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for meth, g in lc.groupby("method"):
            gg = g.groupby("epoch")["val_rel_regret"].mean() * 100
            ax.plot(gg.index, gg.values, label=meth)
        ax.set_xlabel("epoch"); ax.set_ylabel("validation relative regret %"); ax.legend(fontsize=7)
        ax.set_title("E3: learning curves (validation 2022, mean of 3 seeds)")
        fig.tight_layout(); fig.savefig(FIG / "fig10_dfl_learning_curves.png"); plt.close(fig)

    # ---------------- E4 knapsack
    f = OUT / "knapsack" / "knapsack_cap60_results.csv"
    if f.exists():
        k = pd.read_csv(f)
        ks = pd.read_csv(OUT / "knapsack" / "knapsack_cap60_summary.csv")
        md += ["## E4 - Official predopt-benchmarks Knapsack (capacity 60) re-run\n", ks.round(4).to_markdown(index=False), "\n"]
        fig, ax = plt.subplots(figsize=(7, 3.5))
        order = ks.config.tolist()
        ax.boxplot([k[k.config == c].test_regret * 100 for c in order], tick_labels=order, orientation="horizontal")
        ax.set_xlabel("test relative regret (%)"); ax.set_title("E4: Mandi et al. knapsack benchmark, capacity 60")
        fig.tight_layout(); fig.savefig(FIG / "fig11_knapsack.png"); plt.close(fig)

    (OUT / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
