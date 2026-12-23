"""
H2a - Robust optimisation of the basket under price uncertainty (report section 3.2, Table 3 rows
"Price uncertainty" and "Evaluation"):

  Soyster (1973)        every uncertain price at its worst case at the same time
  Bertsimas & Sim (2004) budget of uncertainty Gamma: at most Gamma prices reach their worst case

Each price c_i lies in [cbar_i, cbar_i + chat_i]. The Bertsimas-Sim robust counterpart of the
uncertain cost objective stays a linear programme (their eq. 4 / Theorem 1, objective form):

    min  cbar^T x + Gamma z + sum_i p_i
    s.t. z + p_i >= chat_i x_i,  p_i >= 0, z >= 0,  x in X (the Development 2 basket constraints)

Gamma = 0 is the nominal LP, Gamma = n (33) is Soyster's worst-case model. The optimal value is a
cost bound that holds whenever no more than Gamma prices rise to their worst case.

Price ranges come from historical Sri Lankan price changes, using only data known at the planning
month s: chat_i = cbar_i * q_i, where q_i is the 90th percentile of the positive part of
r_t = mean(c_{t+1..t+3}) / c_t - 1 over the 36 months before s (t <= s-3). cbar = c_s.

Experiments
  (1) price of robustness at three months (2019-09, 2022-01, 2025-06): bound, nominal cost and
      basket for each Gamma; probability that the next quarter's cost exceeds the bound, estimated
      by bootstrap from the 36 months of joint relative changes (keeps their correlation); and
      Bertsimas & Sim's a-priori bound exp(-Gamma^2 / 2n).
  (2) backtest 2016-01 .. 2025-06: a basket planned at month s with prices c_s is bought unchanged
      in months s+1..s+3 at the real prices. Reported: mean realised cost, regret against the best
      fixed basket in hindsight, and how often the realised cost broke the planned bound,
      over all months and in the 2021-10 .. 2022-12 crisis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from hcommon import OUT, SEED
from diet import CotD, basket_prices                                # Development 2 model, unchanged

ODIR = OUT / "h2_robust"
H = 3
WIN = 36
Q = 0.90
GAMMAS = [0, 1, 2, 3, 5, 8, 12, 20, 33]
N_BOOT = 5000
CRISIS = ("2021-10-01", "2022-12-01")


def forward_rel_change(P: pd.DataFrame) -> pd.DataFrame:
    """r_t = mean(c_{t+1..t+H}) / c_t - 1 (indexed by t)."""
    fwd = sum(P.shift(-k) for k in range(1, H + 1)) / H
    return fwd / P - 1.0


def ranges(P, R, s):
    """cbar, chat at planning month s from the WIN months of r_t with t+H <= s."""
    i = P.index.get_loc(s)
    hist = R.iloc[max(0, i - WIN - H + 1): i - H + 1]
    q = hist.clip(lower=0).quantile(Q).values
    cbar = P.iloc[i].values
    return cbar, cbar * q, hist


def robust_lp(m: CotD, cbar, chat, gamma):
    n = m.n
    # variables: x (n) | p (n) | z (1)
    c = np.concatenate([cbar, np.ones(n), [gamma]])
    A1 = np.hstack([m.A_ub, np.zeros((m.A_ub.shape[0], n + 1))])
    A2 = np.hstack([np.diag(chat), -np.eye(n), -np.ones((n, 1))])
    A = np.vstack([A1, A2])
    b = np.concatenate([m.b_ub, np.zeros(n)])
    bounds = list(zip(m.lb, m.ub)) + [(0, None)] * (n + 1)
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    x = res.x[:n].clip(0)
    return x, float(res.fun)


def main():
    rng = np.random.default_rng(SEED)
    m = CotD()
    P = basket_prices()
    R = forward_rel_change(P)
    n = m.n

    # ---------------- (1) price of robustness ----------------
    por = []
    for s in ["2019-09-01", "2022-01-01", "2025-06-01"]:
        s = pd.Timestamp(s)
        cbar, chat, hist = ranges(P, R, s)
        boot = hist.values[rng.integers(0, len(hist), N_BOOT)]          # joint relative changes
        for g in GAMMAS:
            x, bound = robust_lp(m, cbar, chat, g)
            nominal = float(cbar @ x)
            sim_cost = (cbar * (1 + boot)) @ x
            actual = float((sum(P.shift(-k).loc[s].values for k in range(1, H + 1)) / H) @ x)
            por.append({"plan_month": s.strftime("%Y-%m"), "Gamma": g, "robust_bound_LKR_day": bound,
                        "nominal_cost_LKR_day": nominal, "price_of_robustness_%": 0.0,
                        "P_cost_gt_bound_bootstrap": float((sim_cost > bound + 1e-9).mean()),
                        "BS_apriori_bound": float(np.exp(-g ** 2 / (2 * n))),
                        "next_quarter_actual_LKR_day": actual,
                        "n_foods": int((x > 1e-6).sum()),
                        "basket_g_day": "; ".join(f"{f} {v * 1000:.0f}" for f, v in zip(m.foods, x) if v > 1e-4)})
    por = pd.DataFrame(por)
    base = por[por.Gamma == 0].set_index("plan_month").nominal_cost_LKR_day
    por["price_of_robustness_%"] = 100 * (por.nominal_cost_LKR_day / por.plan_month.map(base) - 1)
    por.to_csv(ODIR / "price_of_robustness.csv", index=False)

    # ---------------- (2) backtest ----------------
    months = P.loc["2016-01-01":P.index[-1 - H]].index
    rows = []
    for s in months:
        cbar, chat, _ = ranges(P, R, s)
        i = P.index.get_loc(s)
        future = P.iloc[i + 1: i + 1 + H].values
        cbar_f = future.mean(axis=0)
        _, hind = m.solve(cbar_f)                       # best fixed basket in hindsight
        for g in GAMMAS:
            x, bound = robust_lp(m, cbar, chat, g)
            actual = float(cbar_f @ x)
            rows.append({"plan_month": s, "Gamma": g, "planned_bound": bound, "planned_nominal": float(cbar @ x),
                         "actual_cost": actual, "hindsight_cost": hind,
                         "regret_%": 100 * (actual / hind - 1), "bound_broken": actual > bound + 1e-9,
                         "overrun_vs_bound_%": 100 * (actual / bound - 1)})
    bt = pd.DataFrame(rows)
    bt.to_csv(ODIR / "backtest_all.csv", index=False)
    crisis = bt.plan_month.between(*CRISIS)

    rows = []
    for g in GAMMAS:
        for label, mask in [("all 2016-01..2025-06", np.ones(len(bt), bool)), ("crisis 2021-10..2022-12", crisis)]:
            d = bt[(bt.Gamma == g) & mask]
            # premium of the planned bound over the nominal plan's cost in the same months
            nom = bt[(bt.Gamma == 0) & mask].set_index("plan_month").planned_nominal
            r = {"Gamma": g, "period": label, "plans": len(d),
                 "mean_actual_LKR_day": d.actual_cost.mean(),
                 "mean_regret_%": d["regret_%"].mean(),
                 "p90_regret_%": d["regret_%"].quantile(0.9),
                 "bound_broken_%": 100 * d.bound_broken.mean(),
                 "worst_overrun_vs_bound_%": d["overrun_vs_bound_%"].max(),
                 "bound_premium_over_nominal_%": 100 * (d.set_index("plan_month").planned_bound / nom - 1).mean()}
            rows.append(r)
    summary = pd.DataFrame(rows)
    summary.round(3).to_csv(ODIR / "backtest_summary.csv", index=False)

    print(por[["plan_month", "Gamma", "robust_bound_LKR_day", "nominal_cost_LKR_day", "price_of_robustness_%",
               "P_cost_gt_bound_bootstrap", "BS_apriori_bound", "n_foods"]].round(3).to_string(index=False))
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
