"""
E1 - Monthly Sri Lankan food price forecasting (Development 1, forecasting half).

Reproduces the "ML forecasting of volatile food prices" strand of Development 1
(Zhang et al. 2024: LSTM vs ML models; Ranaweera et al. 2023: tree models best in Sri Lanka)
on the Sri Lankan CCPI monthly item prices (2013-01 .. 2025-09) for the 33 foods of the
downstream basket problem.

Code reuse (food-price-forecasting-main, imported in place, unmodified):
  * runners/run_linear_regression.py, run_random_forest.py, run_xgboost.py, run_lightgbm.py,
    run_catboost.py  -> model definitions + hyper-parameters (train_* functions)
  * src/models/lstm.py  -> LSTMRegressor (multivariate LSTM on the feature matrix)
  * src/feature_engineering.py -> FeatureEngineer.build_features (lags, rolling, EWMA, ...)
  * runners/run_arima.py -> ARIMA(1,1,1) order

Fixes applied on top of the repo (documented in README section 5):
  1. TARGET LEAKAGE: the repo's rolling/EWMA/pct_change features at row t are computed from
     y_t itself (e.g. pct_change_1 = y_t / y_{t-1} - 1, so y_t = lag_1 * (1 + pct_change_1)).
     We shift the whole repo feature row by one month, so the forecast of y_t only uses
     information available at the end of month t-1.  The leaky variant is also run, to
     quantify how much it inflates the scores.
  2. LSTM test windows: LSTMRegressor.predict(X_test) builds windows inside the test set and
     zero-pads the first 11 test months. We predict on [train; test] and keep the test part.
  3. ARIMA: the repo produces a static multi-step forecast; for comparability with the other
     one-step-ahead models we use the same ARIMA(1,1,1) order with one-step-ahead filtering
     on actual past values (parameters estimated on training data only).

Split: train = targets up to 2022-12 (includes the 2022 crisis), test = 2023-01 .. 2025-09
(33 months, one-step-ahead).  Same test window is used by E3 (regret).
"""
from __future__ import annotations

import time
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import FPF_REPO, OUT, SEED, add_repo_to_path, load_macro, load_monthly_prices, regression_metrics
from basket import basket_table

warnings.filterwarnings("ignore")
add_repo_to_path(FPF_REPO)
from src.feature_engineering import FeatureEngineer                     # noqa: E402
from src.models.lstm import LSTMRegressor                              # noqa: E402
from runners.run_linear_regression import train_linear_regression      # noqa: E402
from runners.run_random_forest import train_random_forest              # noqa: E402
from runners.run_xgboost import train_xgboost                          # noqa: E402
from runners.run_lightgbm import train_lightgbm                        # noqa: E402
from runners.run_catboost import train_catboost                        # noqa: E402
from statsmodels.tsa.arima.model import ARIMA                          # noqa: E402

TRAIN_END = pd.Timestamp("2022-12-01")
TEST_START = pd.Timestamp("2023-01-01")
ODIR = OUT / "forecasting"
torch.set_num_threads(2)
N_JOBS = int(__import__("os").environ.get("CM_JOBS", "8"))          # parallel foods (i9-9900K, 16 threads); repo LSTM runs on CUDA when available


def set_seed(s=SEED):
    np.random.seed(s); torch.manual_seed(s)


def make_features(df: pd.DataFrame, target: str, leaky: bool):
    fe = FeatureEngineer(df, target)
    F = fe.build_features()                       # repo features (row t uses y_t)
    y = F[target]
    if leaky:                                     # repo behaviour, kept for comparison only
        X = F.drop(columns=[target])
    else:                                         # information set at end of t-1
        X = F.shift(1).rename(columns={target: "last_value"})
        for c in ["month", "quarter", "year", "month_sin", "month_cos"]:
            X[c] = F[c]                           # calendar of the target month is known
        X = X.iloc[1:]; y = y.iloc[1:]
    return X, y


def split(X, y):
    tr = X.index <= TRAIN_END
    te = X.index >= TEST_START
    return SimpleNamespace(X_train=X[tr], y_train=y[tr], X_test=X[te], y_test=y[te])


# ----------------------------------------------------------- univariate LSTM (Zhang-style)
class UniLSTM(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.fc(o[:, -1]).squeeze(-1)


def univariate_lstm(series: pd.Series, window=12, epochs=400, lr=1e-3, patience=40):
    """Sliding windows of the past `window` prices -> next price. Min-max scaled on train only;
    the last 15 % of training windows are a validation set for early stopping."""
    set_seed()
    s = series.values.astype(float)
    idx = series.index
    tr_mask = idx <= TRAIN_END
    lo, hi = s[tr_mask].min(), s[tr_mask].max()
    z = (s - lo) / (hi - lo)
    Xw = np.stack([z[i - window:i] for i in range(window, len(z))])[..., None]
    yw = z[window:]
    tidx = idx[window:]
    trn = np.where(tidx <= TRAIN_END)[0]
    tst = np.where(tidx >= TEST_START)[0]
    nval = max(6, int(0.15 * len(trn)))
    fit_i, val_i = trn[:-nval], trn[-nval:]
    Xt = torch.tensor(Xw, dtype=torch.float32); yt = torch.tensor(yw, dtype=torch.float32)
    m = UniLSTM(); opt = torch.optim.Adam(m.parameters(), lr=lr); lossf = nn.MSELoss()
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        m.train()
        perm = np.random.permutation(fit_i)
        for b in range(0, len(perm), 16):
            bi = perm[b:b + 16]
            opt.zero_grad(); l = lossf(m(Xt[bi]), yt[bi]); l.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = lossf(m(Xt[val_i]), yt[val_i]).item()
        if v < best - 1e-7:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state); m.eval()
    with torch.no_grad():
        p = m(Xt[tst]).numpy()
    return pd.Series(p * (hi - lo) + lo, index=tidx[tst])


def arima_one_step(series: pd.Series):
    train = series[series.index <= TRAIN_END]
    res = ARIMA(train, order=(1, 1, 1)).fit()
    full = res.apply(series)                       # same parameters, filter on actuals
    pred = full.predict(start=TEST_START, end=series.index[-1])
    return pred


def train_catboost_no_files(split, df, target):
    """The repo's train_catboost, unchanged, but with CatBoost's log files switched off.

    By default CatBoost writes training logs to ./catboost_info (and ./catboost_info/tmp).
    Our parallel workers share one working directory, so they raced to create these
    folders and crashed in a clean copy. allow_writing_files=False only stops the
    logging; the model and its predictions are the same.
    """
    import functools
    import runners.run_catboost as rc
    original = rc.CatBoostRegressor
    rc.CatBoostRegressor = functools.partial(original, allow_writing_files=False)
    try:
        return train_catboost(split, df, target)
    finally:
        rc.CatBoostRegressor = original


ML_MODELS = {
    "LinearRegression": train_linear_regression,
    "RandomForest": train_random_forest,
    "XGBoost": train_xgboost,
    "LightGBM": train_lightgbm,
    "CatBoost": train_catboost_no_files,
}


def run_food(k, r, df, prices, n_total, t0):
    import warnings; warnings.filterwarnings("ignore")
    torch.set_num_threads(2)
    ml_models = ML_MODELS
    rows, metrics, leak_rows = [], [], []
    item, food = r.sl_item, r.food
    print(f"[{k + 1}/{n_total}] {food}  ({time.time() - t0:.0f}s)", flush=True)
    X, y = make_features(df, item, leaky=False)
    sp = split(X, y)
    y_true = sp.y_test
    preds = {"Naive (last value)": sp.X_test["last_value"].values}
    for name, fn in ml_models.items():
        set_seed()
        preds[name] = fn(sp, df, item).predict(sp.X_test)
    # repo LSTM (multivariate) - predict on train+test so test windows have real history
    set_seed()
    lstm = LSTMRegressor(epochs=150, batch_size=16, lr=2e-3, hidden_dim=64, num_layers=2,
                         dropout=0.2, patience=25, seq_len=12)       # = runners/run_lstm.py
    lstm.fit(sp.X_train, sp.y_train)
    allX = pd.concat([sp.X_train, sp.X_test])
    preds["LSTM (repo, multivariate)"] = lstm.predict(allX)[-len(sp.X_test):]
    preds["LSTM (univariate, Zhang-style)"] = univariate_lstm(prices[item]).reindex(y_true.index).values
    preds["ARIMA(1,1,1)"] = arima_one_step(prices[item]).reindex(y_true.index).values

    for mname, p in preds.items():
        m = regression_metrics(y_true.values, p)
        metrics.append({"food": food, "model": mname, **m})
        for t, yt, yp in zip(y_true.index, y_true.values, p):
            rows.append({"month": t, "food": food, "sl_item": item, "model": mname,
                         "y_true": yt, "y_pred": float(yp)})

    # leakage comparison: repo features as-is vs shifted
    Xl, yl = make_features(df, item, leaky=True)
    spl = split(Xl, yl)
    for name in ["LinearRegression", "XGBoost", "LightGBM"]:
        set_seed()
        pl_ = ml_models[name](spl, df, item).predict(spl.X_test)
        ml = regression_metrics(spl.y_test.values, pl_)
        mf = [m for m in metrics if m["food"] == food and m["model"] == name][0]
        leak_rows.append({"food": food, "model": name,
                          "MAPE_repo_features_leaky": ml["MAPE"], "R2_repo_features_leaky": ml["R2"],
                          "MAPE_shifted_no_leak": mf["MAPE"], "R2_shifted_no_leak": mf["R2"]})
    return rows, metrics, leak_rows


def main():
    t0 = time.time()
    prices = load_monthly_prices()
    macro = load_macro()
    df = prices.join(macro, how="left")            # Brent_USD / USD_LKR -> repo econ features
    foods = basket_table()
    rows, metrics, leak_rows = [], [], []
    from joblib import Parallel, delayed
    out = Parallel(n_jobs=N_JOBS, backend="loky", verbose=5)(
        delayed(run_food)(k, r, df, prices, len(foods), t0) for k, r in foods.iterrows())
    for a, b, c in out:
        rows += a; metrics += b; leak_rows += c

    pred_df = pd.DataFrame(rows)
    met_df = pd.DataFrame(metrics)
    leak_df = pd.DataFrame(leak_rows)
    pred_df.to_csv(ODIR / "test_predictions.csv", index=False)
    met_df.to_csv(ODIR / "metrics_by_food_model.csv", index=False)
    leak_df.to_csv(ODIR / "leakage_comparison.csv", index=False)

    summ = met_df.groupby("model").agg(MAPE_mean=("MAPE", "mean"), MAPE_median=("MAPE", "median"),
                                      RMSE_mean=("RMSE", "mean"), MAE_mean=("MAE", "mean"),
                                      R2_median=("R2", "median"))
    wins = met_df.loc[met_df.groupby("food")["MAPE"].idxmin()].model.value_counts()
    summ["n_foods_best_MAPE"] = wins.reindex(summ.index).fillna(0).astype(int)
    summ = summ.sort_values("MAPE_mean")
    summ.round(3).to_csv(ODIR / "summary_by_model.csv")
    print(summ.round(3).to_string())
    print(leak_df.groupby("model")[["MAPE_repo_features_leaky", "MAPE_shifted_no_leak",
                                    "R2_repo_features_leaky", "R2_shifted_no_leak"]].median().round(3))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
