"""
E3 - Predict-then-Optimise vs Decision-Focused Learning on the Sri Lankan least-cost
nutritious food basket (Development 1, decision half).

Problem: every month t a planner must fix the basket x_t (kg/day of 33 foods) before the
month's prices c_t are observed, by solving the basket LP (basket.py) with forecast prices.
Regret (report eq. 1; Mandi et al. 2024 eq. 3):   regret_t = c_t^T x(c_hat_t) - c_t^T x*(c_t)
Relative regret (Mandi et al. 2024, used in all their tables/figures) = regret_t / c_t^T x*(c_t).

Predictive model (same for every method; Mandi et al. use a linear model shared across items
for knapsack/energy):  c_hat_{i,t} = p_{i,t-1} * (1 + theta^T phi_{i,t} + beta_i)
phi_{i,t}: 12 standardised features known at the end of month t-1 (item momentum at 1/3/6/12
months, last year's same-month change, deviation from 6-month mean, 6-month volatility,
USD/LKR and Brent changes, change in the repository's food price index ('Index' column), month sin/cos).
theta, beta are initialised at 0 => the untrained model is the naive "last month" forecast.

Training losses (all imported unmodified from predopt-benchmarks-main/Knapsack, minimize=True):
  MSE (two-stage / PtO)       - prediction-focused baseline
  SPO+                        - Trainer/diff_layer.SPOlayer        (Elmachtoub & Grigas 2022)
  DBB                         - Trainer/diff_layer.DBBlayer        (Pogancic et al. 2020)
  FY (Fenchel-Young)          - DPO/fenchel_young.FenchelYoungLoss (Berthet et al. 2020)
  DPO (perturbed optimiser)   - DPO/perturbations.perturbed        (Berthet et al. 2020)
  NCE, MAP (solution caching) - Trainer/CacheLosses.NCE / MAP      (Mulamba et al. 2021)

Split: train 2014-02..2021-12 (95 months), validation 2022 (12, crisis year; used for
hyper-parameter and epoch selection by validation regret, as in Mandi et al.), test
2023-01..2025-09 (33 months, identical to E1).
"""
from __future__ import annotations

import itertools
import json
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import OUT, PREDOPT, SEED, add_repo_to_path, load_macro, load_monthly_prices
from basket import BasketLP, basket_prices, basket_table

warnings.filterwarnings("ignore")
add_repo_to_path(PREDOPT / "Knapsack")
from Trainer.diff_layer import SPOlayer, DBBlayer          # noqa: E402
from Trainer.utils import batch_solve, growpool_fn          # noqa: E402
from Trainer.CacheLosses import NCE, MAP                    # noqa: E402
from DPO import fenchel_young as fy                         # noqa: E402
from DPO import perturbations                               # noqa: E402

ODIR = OUT / "dfl"
SCALE = 1000.0                     # costs given to the DFL layers in thousand LKR / kg
TRAIN = ("2014-02-01", "2021-12-01")
VAL = ("2022-01-01", "2022-12-01")
TEST = ("2023-01-01", "2025-09-01")
EPOCHS, BATCH = 40, 12
torch.set_num_threads(1)


# ------------------------------------------------------------------ data
def build_dataset():
    P = basket_prices()                                     # LKR/kg, months x foods
    raw = load_monthly_prices()
    macro = load_macro()
    L = P.shift(1)
    ret = P.pct_change()
    feats = {
        "mom1": P.shift(1) / P.shift(2) - 1,
        "mom3": P.shift(1) / P.shift(4) - 1,
        "mom6": P.shift(1) / P.shift(7) - 1,
        "mom12": P.shift(1) / P.shift(13) - 1,
        "seas": P.shift(11) / P.shift(12) - 1,             # same calendar transition last year
        "dev6": P.shift(1) / P.shift(1).rolling(6).mean() - 1,
        "vol6": ret.shift(1).rolling(6).std(),
    }
    common_f = {
        "fx1": macro["USD_LKR"].shift(1) / macro["USD_LKR"].shift(2) - 1,
        "brent1": macro["Brent_USD"].shift(1) / macro["Brent_USD"].shift(2) - 1,
        "cpi1": raw["Index"].shift(1) / raw["Index"].shift(2) - 1,
        "msin": pd.Series(np.sin(2 * np.pi * P.index.month / 12), index=P.index),
        "mcos": pd.Series(np.cos(2 * np.pi * P.index.month / 12), index=P.index),
    }
    months = P.index[(P.index >= TRAIN[0]) & (P.index <= TEST[1])]
    nf = len(feats) + len(common_f)
    Phi = np.zeros((len(months), P.shape[1], nf))
    for k, (name, F) in enumerate(feats.items()):
        Phi[:, :, k] = F.loc[months].values
    for k, (name, s) in enumerate(common_f.items()):
        Phi[:, :, len(feats) + k] = s.loc[months].values[:, None]
    Phi = np.nan_to_num(Phi)
    tr = (months >= TRAIN[0]) & (months <= TRAIN[1])
    mu = Phi[tr].reshape(-1, nf).mean(0); sd = Phi[tr].reshape(-1, nf).std(0) + 1e-9
    Phi = (Phi - mu) / sd
    return months, Phi, L.loc[months].values, P.loc[months].values, list(feats) + list(common_f)


class LinearPricePredictor(nn.Module):
    def __init__(self, nf, n_items):
        super().__init__()
        self.theta = nn.Linear(nf, 1, bias=False)
        nn.init.zeros_(self.theta.weight)
        self.beta = nn.Parameter(torch.zeros(n_items))

    def forward(self, phi, last):
        return last * (1 + self.theta(phi).squeeze(-1) + self.beta)


class ScaledSolver:
    """predopt layers call solver.solve(numpy_vector); costs arrive in thousand LKR/kg."""
    def __init__(self, lp):
        self.lp = lp

    def solve(self, y):
        return self.lp.solve(np.asarray(y, float) * SCALE).astype(np.float32)


# ------------------------------------------------------------------ training
def make_loss(method, hp, solver, init_sols):
    if method == "MSE":
        return lambda yh, y, sol, last: (((yh - y) / last) ** 2).mean()
    if method == "SPO+":
        layer = SPOlayer(solver, minimize=True)
        return lambda yh, y, sol, last: layer(yh, y, sol) / len(y)
    if method == "DBB":
        layer = DBBlayer(solver, lambda_val=hp["lambda_val"], minimize=True)
        return lambda yh, y, sol, last: ((layer(yh, y, sol) - sol) * y).sum(-1).mean()
    if method == "FY":
        crit = fy.FenchelYoungLoss(lambda y_: batch_solve(solver, y_), num_samples=hp["num_samples"],
                                   sigma=hp["sigma"], noise="normal", maximize=False, batched=True,
                                   device=torch.device("cpu"))   # LP solver is CPU-bound
        return lambda yh, y, sol, last: crit(yh, sol).mean()
    if method == "DPO":
        @perturbations.perturbed(num_samples=hp["num_samples"], sigma=hp["sigma"], noise="normal", batched=True,
                                 device=torch.device("cpu"))
        def dpo_layer(y_):
            return batch_solve(solver, y_)
        return lambda yh, y, sol, last: ((dpo_layer(yh) - sol) * y).sum(-1).mean()
    if method in ("NCE", "MAP"):
        state = {"cache": torch.from_numpy(np.unique(init_sols, axis=0)).float()}
        lf = NCE(minimize=True) if method == "NCE" else MAP(minimize=True)

        def loss(yh, y, sol, last):
            if np.random.random() < hp.get("growth", 0.1):
                state["cache"] = growpool_fn(solver, state["cache"], yh)
            return lf(yh, y, sol, state["cache"])
        return loss
    raise ValueError(method)


def evaluate(model, lp, Phi, L, C, Xstar, idx):
    with torch.no_grad():
        chat = model(torch.tensor(Phi[idx], dtype=torch.float32),
                     torch.tensor(L[idx], dtype=torch.float32)).numpy()
    regs, rels = [], []
    for k, i in enumerate(idx):
        xh = lp.solve(chat[k])
        opt = C[i] @ Xstar[i]
        r = C[i] @ xh - opt
        regs.append(r); rels.append(r / opt)
    mape = np.mean(np.abs(chat - C[idx]) / C[idx]) * 100
    return float(np.mean(rels)), float(np.mean(regs)), float(mape), chat, np.array(rels), np.array(regs)


def train_one(method, hp, data, seed):
    months, Phi, L, C, Xstar, lp, idx = data
    torch.manual_seed(seed); np.random.seed(seed)
    solver = ScaledSolver(lp)
    model = LinearPricePredictor(Phi.shape[2], Phi.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    tr = idx["train"]
    loss_fn = make_loss(method, hp, solver, Xstar[tr].astype(np.float32))
    PhiT = torch.tensor(Phi, dtype=torch.float32)
    LT = torch.tensor(L / SCALE, dtype=torch.float32)
    CT = torch.tensor(C / SCALE, dtype=torch.float32)
    ST = torch.tensor(Xstar, dtype=torch.float32)
    best = (evaluate(model, lp, Phi, L, C, Xstar, idx["val"])[0], 0,
            {k: v.clone() for k, v in model.state_dict().items()})
    curve = [{"epoch": 0, "val_rel_regret": best[0]}]
    for ep in range(1, EPOCHS + 1):
        perm = np.random.permutation(tr)
        for b in range(0, len(perm), BATCH):
            bi = perm[b:b + BATCH]
            opt.zero_grad()
            yh = model(PhiT[bi], LT[bi])
            loss = loss_fn(yh, CT[bi], ST[bi], LT[bi])
            loss.backward()
            opt.step()
        v = evaluate(model, lp, Phi, L, C, Xstar, idx["val"])[0]
        curve.append({"epoch": ep, "val_rel_regret": v})
        if v < best[0] - 1e-9:
            best = (v, ep, {k: t.clone() for k, t in model.state_dict().items()})
    model.load_state_dict(best[2])
    return model, best, curve


GRID = {
    "MSE":  [{"lr": lr} for lr in (0.005, 0.02)],
    "SPO+": [{"lr": lr} for lr in (0.005, 0.02)],
    "DBB":  [{"lr": lr, "lambda_val": lam} for lr, lam in itertools.product((0.005, 0.02), (0.1, 1.0))],
    "FY":   [{"lr": lr, "sigma": s, "num_samples": 5} for lr, s in itertools.product((0.005, 0.02), (0.01, 0.05))],
    "DPO":  [{"lr": lr, "sigma": s, "num_samples": 5} for lr, s in itertools.product((0.005, 0.02), (0.01, 0.05))],
    "NCE":  [{"lr": lr, "growth": 0.1} for lr in (0.005, 0.02)],
    "MAP":  [{"lr": lr, "growth": 0.1} for lr in (0.005, 0.02)],
}
SEEDS = [0, 1, 2]
N_JOBS = int(__import__("os").environ.get("CM_JOBS", "14"))        # parallel training runs (CPU-bound: every DFL step solves basket LPs with HiGHS)


def _job(method, hp, seed, data):
    """Worker: train one (method, hp, seed); return picklable results only."""
    import warnings; warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    model, (v, ep, _), curve = train_one(method, hp, data, seed)
    return method, hp, seed, v, ep, {k: t.detach().cpu() for k, t in model.state_dict().items()}, curve


def main():
    t0 = time.time()
    months, Phi, L, C, fnames = build_dataset()
    lp = BasketLP()
    Xstar = np.stack([lp.solve(c) for c in C])
    m = pd.Series(range(len(months)), index=months)
    idx = {"train": m[TRAIN[0]:TRAIN[1]].values, "val": m[VAL[0]:VAL[1]].values, "test": m[TEST[0]:TEST[1]].values}
    data = (months, Phi, L, C, Xstar, lp, idx)
    foods = basket_table().food.tolist()
    print({k: len(v) for k, v in idx.items()}, "features:", fnames, flush=True)

    # naive (untrained, theta=beta=0) reference
    naive = LinearPricePredictor(Phi.shape[2], Phi.shape[1])
    rows, preds, tuning, curves, monthly = [], [], [], [], []
    for split_name in ("val", "test"):
        rr, ar, mp, _, rels, regs = evaluate(naive, lp, Phi, L, C, Xstar, idx[split_name])
        rows.append({"method": "Naive (last month, theta=0)", "seed": 0, "split": split_name,
                     "rel_regret_%": rr * 100, "abs_regret_LKR_day": ar, "MAPE_%": mp})

    from joblib import Parallel, delayed
    par = Parallel(n_jobs=N_JOBS, backend="loky", verbose=10)
    # 1) hyper-parameter selection on validation regret (seed 0), all configs in parallel
    tune_out = par(delayed(_job)(method, hp, 0, data) for method, grid in GRID.items() for hp in grid)
    best_hp = {}
    for method, hp, _, v, ep, _, _ in tune_out:
        tuning.append({"method": method, **hp, "val_rel_regret_%": v * 100, "best_epoch": ep})
        print(f"  tune {method} {hp} -> val rel regret {v*100:.3f}% (ep {ep})", flush=True)
        if method not in best_hp or v < best_hp[method][1]:
            best_hp[method] = (hp, v)
    print(f"tuning done [{time.time()-t0:.0f}s]", flush=True)
    # 2) final runs, 3 seeds per method, in parallel
    final_out = par(delayed(_job)(method, best_hp[method][0], seed, data) for method in GRID for seed in SEEDS)
    for method, hp, seed, v, ep, state, curve in final_out:
        model = LinearPricePredictor(Phi.shape[2], Phi.shape[1])
        model.load_state_dict(state)
        for c in curve:
            curves.append({"method": method, "seed": seed, **c})
        for split_name in ("val", "test"):
            rr, ar, mp, chat, rels, regs = evaluate(model, lp, Phi, L, C, Xstar, idx[split_name])
            rows.append({"method": method, "seed": seed, "split": split_name, "rel_regret_%": rr * 100,
                         "abs_regret_LKR_day": ar, "MAPE_%": mp, "best_epoch": ep, "hp": json.dumps(hp)})
            if split_name == "test":
                for k, i in enumerate(idx["test"]):
                    monthly.append({"method": method, "seed": seed, "month": months[i],
                                    "rel_regret_%": rels[k] * 100, "abs_regret_LKR_day": regs[k],
                                    "optimal_cost_LKR_day": C[i] @ Xstar[i]})
                    for j, f in enumerate(foods):
                        preds.append({"method": method, "seed": seed, "month": months[i], "food": f,
                                      "c_true": C[i, j], "c_hat": chat[k, j]})
        print(f"  final {method} seed {seed}: test rel regret {rows[-1]['rel_regret_%']:.3f}%  "
              f"MAPE {rows[-1]['MAPE_%']:.2f}%", flush=True)
        if seed == SEEDS[-1]:
            theta = model.theta.weight.detach().numpy().ravel()
            pd.Series(theta, index=fnames).to_csv(ODIR / f"theta_{method.replace('+','plus')}_seed{seed}.csv")

    # naive monthly regrets for plots
    _, _, _, _, rels, regs = evaluate(naive, lp, Phi, L, C, Xstar, idx["test"])
    for k, i in enumerate(idx["test"]):
        monthly.append({"method": "Naive (last month, theta=0)", "seed": 0, "month": months[i],
                        "rel_regret_%": rels[k] * 100, "abs_regret_LKR_day": regs[k],
                        "optimal_cost_LKR_day": C[i] @ Xstar[i]})

    res = pd.DataFrame(rows)
    res.to_csv(ODIR / "dfl_results_all_seeds.csv", index=False)
    pd.DataFrame(tuning).to_csv(ODIR / "dfl_hyperparameter_tuning.csv", index=False)
    pd.DataFrame(curves).to_csv(ODIR / "dfl_learning_curves.csv", index=False)
    pd.DataFrame(monthly).to_csv(ODIR / "dfl_test_monthly_regret.csv", index=False)
    pd.DataFrame(preds).to_csv(ODIR / "dfl_test_price_predictions.csv", index=False)
    summ = res.groupby(["split", "method"]).agg(
        rel_regret_mean=("rel_regret_%", "mean"), rel_regret_sd=("rel_regret_%", "std"),
        abs_regret_LKR_day=("abs_regret_LKR_day", "mean"), MAPE_mean=("MAPE_%", "mean")).round(3)
    summ.to_csv(ODIR / "dfl_summary.csv")
    print(summ.to_string())
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
