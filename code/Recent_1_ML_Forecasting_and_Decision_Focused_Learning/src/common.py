"""
common.py - shared paths, data loaders and metrics for the Development 1 reproduction.

The original repositories are copied unchanged into ../external/, so the reused code is
exactly the code that was downloaded.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- paths
D1_DIR = Path(__file__).resolve().parents[1]                     # this implementation folder
EXT = D1_DIR / "external"                                       # copies of the source repositories
FPF_REPO = EXT / "food-price-forecasting-main"                  # Sri Lanka monthly forecasting repo
VEG_REPO = EXT / "SL-Vegetable-Price-Forecaster-Org-main"       # HARTI weekly vegetable data
PREDOPT = EXT / "predopt-benchmarks-main"                       # Mandi et al. (2024) official code
LCD_REPO = EXT / "Least-Cost-Diet-Optimiser-main"               # USDA SR Legacy tables

DATA = D1_DIR / "data"
OUT = D1_DIR / "outputs"
for sub in ["", "forecasting", "vegetables", "basket", "dfl", "knapsack"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)
DATA.mkdir(exist_ok=True)

SEED = 42


def add_repo_to_path(repo: Path) -> None:
    p = str(repo)
    if p not in sys.path:
        sys.path.insert(0, p)


# ---------------------------------------------------------------- data
def load_monthly_prices() -> pd.DataFrame:
    """Sri Lankan monthly average retail prices (DCS CCPI item prices) 2013-01 .. 2025-09.

    Source: food-price-forecasting-main/data/food_prices.xlsx (unchanged)."""
    df = pd.read_excel(FPF_REPO / "data" / "food_prices.xlsx", sheet_name="Sheet1")
    df["Month"] = pd.to_datetime(df["Month"])
    df = df.set_index("Month").sort_index().asfreq("MS")
    df = df.interpolate(limit_direction="both")
    return df


def load_macro() -> pd.DataFrame:
    """Brent crude (USD/bbl) and USD/LKR monthly, exported by the same repo."""
    m = pd.read_csv(FPF_REPO / "exported_data" / "macroeconomic_and_energy_indicators.csv",
                    parse_dates=["Date"]).set_index("Date").sort_index().asfreq("MS")
    return m[["Brent_USD", "USD_LKR"]].interpolate(limit_direction="both")


# ---------------------------------------------------------------- metrics
def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, float).ravel()
    y_pred = np.asarray(y_pred, float).ravel()
    err = y_pred - y_true
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    mask = y_true != 0
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE": float(np.mean(np.abs(err[mask] / y_true[mask])) * 100),
        "R2": float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
    }


def relative_errors(y_true, y_pred, y_train_mean) -> dict:
    """RAE and RRSE as defined by WEKA / Ranaweera et al. (2023): errors relative to
    a predictor that always outputs the mean (here: mean of training targets)."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    rae = np.sum(np.abs(y_pred - y_true)) / np.sum(np.abs(y_train_mean - y_true)) * 100
    rrse = np.sqrt(np.sum((y_pred - y_true) ** 2) / np.sum((y_train_mean - y_true) ** 2)) * 100
    return {"RAE_%": float(rae), "RRSE_%": float(rrse)}


def safe_name(s: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", s).strip("_")
