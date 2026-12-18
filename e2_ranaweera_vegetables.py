"""
E2 - Replication of Ranaweera, Rathnayake & Ananda (2023) "Crop price prediction using machine
learning approaches: reference to the Sri Lankan vegetable market" (J. Management Matters 10(1)).

Paper set-up (from the PDF): 4 crops - beans, eggplant (brinjal), carrot, pumpkin; 5 economic
centres - Dambulla, Thambuttegama, Nuwara Eliya, Narahenpita, Embilipitiya; predictors rainfall,
temperature, diesel price and production; models Linear Regression, SMOreg (SVR), Multilayer
Perceptron, Random Forest, M5P (WEKA 3.8.6); metrics MAE, RMSE, RAE, RRSE. Daily data 2018-2021.
Finding: Random Forest best for all four crops.

Data actually available here (SL-Vegetable-Price-Forecaster repo, HARTI): weekly retail prices
2013-2019, 12 vegetables x 14 markets, with weekly rain/temperature of growing regions, Lanka auto
diesel price and USD rate. Differences: weekly not daily; 2013-2019 not 2018-2021; no production
series (not in any provided file); Narahenpita is not a HARTI market, Colombo is used instead.

Two feature sets:
  A  "paper-faithful"  : rain_sum, mean_apparent_temperature, diesel price (same-week values)
  B  "forecasting"     : A + price lags 1-4 + rain/temperature lags 1-4 + week-of-year sin/cos
                         (lag design reused from the repo's 5.1 Train_forecasting.csv)
Two evaluation protocols:
  CV10  : 10-fold cross-validation with shuffling (WEKA default; likely the paper's protocol)
  TIME  : chronological hold-out, train 2013-2017, test 2018-2019 (honest forecasting test)
M5P is not in scikit-learn: substituted by a LightGBM model tree with linear leaves
(linear_tree=True), which shares M5P's idea of piecewise-linear regression trees.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from common import OUT, SEED, VEG_REPO, regression_metrics, relative_errors

warnings.filterwarnings("ignore")
ODIR = OUT / "vegetables"
CROPS = {"GREEN BEANS": "Beans", "BRINJALS": "Eggplant (brinjal)", "CARROT": "Carrot", "PUMPKIN": "Pumpkin"}
MARKETS = ["Dambulla", "Thambuththegama", "Nuwaraeliya", "Embilipitiya", "Colombo"]


def models():
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "SMOreg (SVR-RBF)": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=100, epsilon=1.0)),
        "Multilayer Perceptron": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32,), max_iter=3000,
                                                                              random_state=SEED, early_stopping=True)),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=2),
        "M5P-like model tree": LGBMRegressor(linear_tree=True, n_estimators=200, num_leaves=8, learning_rate=0.05,
                                             min_child_samples=20, random_state=SEED, verbose=-1, n_jobs=1),
        "XGBoost (repo-style)": XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
                                             colsample_bytree=0.8, random_state=SEED, verbosity=0, n_jobs=1),
    }


def load():
    d = pd.read_csv(VEG_REPO / "3. Data Preprocessing" / "3.7 - Combining Datasets" / "Outputs" / "Final_Combined_data.csv")
    d = d[d.vegetable_type.isin(CROPS) & d.retail_market.isin(MARKETS)].copy()
    d["wk"] = d.week.str.replace("w", "").astype(int)
    g = (d.groupby(["vegetable_type", "year", "wk"])
           .agg(price=("retail_price", "mean"), rain=("rain_sum", "mean"),
                temp=("mean_apparent_temperature", "mean"), diesel=("lanka_auto_diesel_price", "mean"))
           .reset_index().sort_values(["vegetable_type", "year", "wk"]))
    return g


def add_features(s: pd.DataFrame) -> pd.DataFrame:
    s = s.copy()
    for k in range(1, 5):
        s[f"price_lag_{k}"] = s.price.shift(k)
        s[f"rain_lag_{k}"] = s.rain.shift(k)
        s[f"temp_lag_{k}"] = s.temp.shift(k)
    s["wk_sin"] = np.sin(2 * np.pi * s.wk / 52); s["wk_cos"] = np.cos(2 * np.pi * s.wk / 52)
    return s.dropna()


FEATS = {
    "A_paper_faithful": ["rain", "temp", "diesel"],
    "B_forecasting": ["rain", "temp", "diesel"] + [f"{v}_lag_{k}" for v in ("price", "rain", "temp") for k in range(1, 5)]
                     + ["wk_sin", "wk_cos"],
}


def score(y_true, y_pred, y_train_mean):
    m = regression_metrics(y_true, y_pred)
    return {**m, **relative_errors(y_true, y_pred, y_train_mean)}


def main():
    t0 = time.time()
    g = load()
    g.to_csv(ODIR / "harti_weekly_4crops_5markets.csv", index=False)
    rows, preds = [], []
    for crop, label in CROPS.items():
        s = add_features(g[g.vegetable_type == crop].reset_index(drop=True))
        for fs, cols in FEATS.items():
            X, y = s[cols].values, s.price.values
            # --- CV10
            kf = KFold(10, shuffle=True, random_state=SEED)
            for name, mdl in models().items():
                yp = np.zeros_like(y)
                for tr, te in kf.split(X):
                    mdl.fit(X[tr], y[tr]); yp[te] = mdl.predict(X[te])
                rows.append({"crop": label, "features": fs, "protocol": "CV10", "model": name,
                             **score(y, yp, y.mean()), "n": len(y)})
            # --- TIME
            tr = (s.year <= 2017).values; te = ~tr
            for name, mdl in models().items():
                mdl.fit(X[tr], y[tr]); yp = mdl.predict(X[te])
                rows.append({"crop": label, "features": fs, "protocol": "TIME (train 2013-17, test 2018-19)",
                             "model": name, **score(y[te], yp, y[tr].mean()), "n": int(te.sum())})
                for (yr, wk), yt, ypp in zip(s.loc[te, ["year", "wk"]].values, y[te], yp):
                    preds.append({"crop": label, "features": fs, "model": name, "year": yr, "week": wk,
                                  "y_true": yt, "y_pred": ypp})
        print(f"{label} done [{time.time()-t0:.0f}s]", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(ODIR / "ranaweera_replication_metrics.csv", index=False)
    pd.DataFrame(preds).to_csv(ODIR / "ranaweera_time_holdout_predictions.csv", index=False)
    best = res.loc[res.groupby(["crop", "features", "protocol"])["RRSE_%"].idxmin(),
                   ["crop", "features", "protocol", "model", "RRSE_%", "MAE", "MAPE"]]
    best.to_csv(ODIR / "best_model_per_crop.csv", index=False)
    print(best.round(2).to_string(index=False))
    piv = res.pivot_table(index=["features", "protocol", "model"], values=["MAE", "RMSE", "RAE_%", "RRSE_%", "MAPE"],
                          aggfunc="mean").round(2)
    piv.to_csv(ODIR / "summary_mean_over_crops.csv")
    print(piv.to_string())


if __name__ == "__main__":
    main()
