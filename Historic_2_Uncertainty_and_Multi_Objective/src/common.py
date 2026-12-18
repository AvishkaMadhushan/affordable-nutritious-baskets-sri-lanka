"""
common.py - shared paths and data loaders for the Sri Lankan basket model.
Copied from Recent_2 (Development 2) so this folder runs on its own.

The data come from copies of the source repositories in ../external/ (unchanged files).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

D2_DIR = Path(__file__).resolve().parents[1]                         # this implementation folder
EXT = D2_DIR / "external"                                           # copies of the source repositories
LCD_REPO = EXT / "Least-Cost-Diet-Optimiser-main"                  # USDA SR Legacy tables
FPF_REPO = EXT / "food-price-forecasting-main"                     # Sri Lankan monthly retail prices

DATA = D2_DIR / "data"
OUT = D2_DIR / "outputs"
FIG = OUT / "figures"
for sub in [""]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)
DATA.mkdir(exist_ok=True)

SEED = 42


def load_monthly_prices() -> pd.DataFrame:
    """Sri Lankan monthly average retail prices (DCS) 2013-01 .. 2025-09, from
    food-price-forecasting-main/data/food_prices.xlsx (unchanged). Gaps are linearly interpolated."""
    df = pd.read_excel(FPF_REPO / "data" / "food_prices.xlsx", sheet_name="Sheet1")
    df["Month"] = pd.to_datetime(df["Month"])
    df = df.set_index("Month").sort_index().asfreq("MS")
    return df.interpolate(limit_direction="both")


def load_macro() -> pd.DataFrame:
    """USD/LKR and Brent monthly, exported by the same repo."""
    m = pd.read_csv(FPF_REPO / "exported_data" / "macroeconomic_and_energy_indicators.csv",
                    parse_dates=["Date"]).set_index("Date").sort_index().asfreq("MS")
    return m[["Brent_USD", "USD_LKR"]].interpolate(limit_direction="both")


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", s).strip("_")
