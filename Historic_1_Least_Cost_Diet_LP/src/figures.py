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


def fig1_stigler():
    s = pd.read_csv(OUT / "h1_stigler" / "nutrient_supply_and_shadow_prices.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    y = np.arange(len(s))
    ax[0].barh(y - 0.2, s.Stigler_pct_of_req, 0.4, label="Stigler 1945 diet ($39.93/yr)")
    ax[0].barh(y + 0.2, s.LP_pct_of_req, 0.4, label="Simplex optimum ($39.66/yr)")
    ax[0].axvline(100, color="k", lw=0.8)
    ax[0].set_yticks(y, s.nutrient); ax[0].set_xlabel("% of daily requirement"); ax[0].legend(fontsize=7)
    ax[0].set_title("H1a  Stigler's diet problem: nutrient supply")
    b = s[s.binding_in_LP]
    ax[1].barh(b.nutrient, b["shadow_price_$_per_year_per_unit"] * b.requirement)
    ax[1].set_xlabel("shadow price x requirement ($ per year)")
    ax[1].set_title("Binding nutrients and their shadow prices")
    fig.tight_layout(); fig.savefig(FIG / "fig1_stigler.png"); plt.close(fig)


def fig2_cona_coca():
    d = pd.read_csv(OUT / "h1_srilanka" / "cona_coca_monthly.csv", parse_dates=["month"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(d.month, d.CoNA_LKR_day, label="CoNA (nutrient-adequate LP)")
    ax[0].plot(d.month, d.CoCA_LKR_day, label="CoCA (energy only)")
    ax[0].scatter([pd.Timestamp("2022-07-01")] * 2, [1707 / 4, 468 / 4], c="red", marker="x", zorder=5,
                  label="Udari et al. 2022, per person")
    ax[0].set_ylabel("LKR per adult per day"); ax[0].legend(fontsize=7); ax[0].set_title("H1b  Least-cost diets, Sri Lanka")
    ax[1].plot(d.month, d.CoNA_over_CoCA)
    ax[1].axhline(2.66, color="grey", ls="--", label="Bai et al. 2021, 177 countries (2.66)")
    ax[1].set_ylabel("CoNA / CoCA"); ax[1].legend(fontsize=7); ax[1].set_title("Cost of nutrients vs cost of calories")
    fig.tight_layout(); fig.savefig(FIG / "fig2_cona_coca.png"); plt.close(fig)

if __name__ == "__main__":
    fig1_stigler()
    fig2_cona_coca()
    print("figures written to", FIG)
