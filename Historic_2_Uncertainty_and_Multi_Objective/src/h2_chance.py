"""
H2b - Chance-constrained programming (Charnes & Cooper 1959) for uncertain nutrient contents,
in the style of van de Panne & Popp (1963), who made the protein constraint of a least-cost
cattle feed hold with a chosen probability (report section 3.2).

Historic claim checked (report section 3.1): "If an LP meets a protein requirement using average
protein values, the real mix can fall short about half the time."

Nutrient content a_ij of food i is random, a_ij ~ Normal(abar_ij, sigma_ij^2), independent across
foods. The individual chance constraint P(sum_i a_ij x_i >= r_j) >= alpha has the deterministic
equivalent (Charnes & Cooper; the form van de Panne & Popp solved)

    abar_j^T x - z_alpha * || diag(sigma_j) x ||_2 >= r_j            (second-order cone)

alpha = 0.5 gives the ordinary LP. Here it is applied to every minimum-nutrient constraint of the
Sri Lankan basket (Development 2's diet.py), and also to protein alone, as van de Panne & Popp did.

sigma_ij is taken from the USDA SR Legacy table that is already in the folder
(Least-Cost-Diet-Optimiser-main/food_nutrient.csv, columns min and max): sigma = (max - min) / 4
where that range is reported. Where it is not, the median coefficient of variation of the same
nutrient across the other foods is used. CVs are capped at 0.5. This is an assumption (README).

Each solution is checked by Monte Carlo: 20,000 draws of the nutrient table, and the share of
draws in which every requirement (or each one separately) is met.
Month: 2025-09 prices.
"""
from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.stats import norm

from hcommon import OUT, SEED
from diet import CotD, basket_prices, basket_table, REQUIREMENTS
from common import LCD_REPO                                       # Development 2 paths

ODIR = OUT / "h2_chance"
ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
N_MC = 20000
CV_CAP = 0.5


def nutrient_sd(m: CotD) -> tuple[np.ndarray, pd.DataFrame]:
    bt = basket_table()
    fn = pd.read_csv(LCD_REPO / "food_nutrient.csv", low_memory=False,
                     usecols=["fdc_id", "nutrient_id", "amount", "min", "max"])
    fn = fn[fn.fdc_id.isin(set(bt.fdc_id))]
    cv = np.full(m.A.shape, np.nan)
    for i, r in bt.iterrows():
        sub = fn[fn.fdc_id == r.fdc_id].set_index("nutrient_id")
        for j, (name, (nids, _, _)) in enumerate(REQUIREMENTS.items()):
            for nid in nids:
                if nid in sub.index:
                    row = sub.loc[nid]
                    if isinstance(row, pd.DataFrame):
                        row = row.iloc[0]
                    if pd.notna(row["min"]) and pd.notna(row["max"]) and row.amount > 0:
                        cv[i, j] = (row["max"] - row["min"]) / 4.0 / row.amount
                    break
    source = np.where(np.isnan(cv), "median CV of nutrient (imputed)", "USDA min-max range / 4")
    overall = np.nanmedian(cv)
    med = np.array([np.nanmedian(col) if np.isfinite(col).any() else overall for col in cv.T])
    cv = np.where(np.isnan(cv), med[None, :], cv)
    cv = np.clip(cv, 0, CV_CAP)
    info = pd.DataFrame(cv, index=m.foods, columns=m.nutrients)
    return m.A * cv, info, pd.DataFrame(source, index=m.foods, columns=m.nutrients)


def solve_cc(m: CotD, c, sd, alpha, which):
    x = cp.Variable(m.n, nonneg=True)
    z = norm.ppf(alpha)
    cons = [x >= m.lb, x <= m.ub]
    for k, name in enumerate(m.row_names):                      # keep upper limits / group / weight rows
        if not name.endswith(">="):
            cons.append(m.A_ub[k] @ x <= m.b_ub[k])
    for j, (name, (_, lo, _)) in enumerate(REQUIREMENTS.items()):
        if lo is None:
            continue
        if name in which and alpha > 0.5:
            cons.append(m.A[:, j] @ x - z * cp.norm(cp.multiply(sd[:, j], x), 2) >= lo)
        else:
            cons.append(m.A[:, j] @ x >= lo)
    prob = cp.Problem(cp.Minimize(c @ x), cons)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        return None, np.inf
    return np.clip(x.value, 0, None), float(prob.value)


def monte_carlo(m: CotD, x, sd, rng):
    mins = [(j, lo) for j, (_, (_, lo, _)) in enumerate(REQUIREMENTS.items()) if lo is not None]
    J = [j for j, _ in mins]
    lo = np.array([l for _, l in mins])
    mean = m.A[:, J].T @ x                                         # supply means
    sdv = np.sqrt((sd[:, J] ** 2).T @ (x ** 2))                     # independent foods
    draws = mean[None, :] + rng.standard_normal((N_MC, len(J))) * sdv[None, :]
    ok = draws >= lo[None, :]
    return ok.all(axis=1).mean(), pd.Series(ok.mean(axis=0), index=[m.nutrients[j] for j in J])


def main():
    rng = np.random.default_rng(SEED)
    m = CotD()
    c = basket_prices().loc["2025-09-01"].values
    sd, cv, src = nutrient_sd(m)
    cv.round(4).to_csv(ODIR / "nutrient_cv_used.csv")
    src.to_csv(ODIR / "nutrient_cv_source.csv")
    all_min = [k for k, v in REQUIREMENTS.items() if v[1] is not None]

    rows, per_nutr = [], []
    for scope, which in [("protein only (van de Panne & Popp)", ["Protein_g"]), ("all minimum nutrients", all_min)]:
        for a in ALPHAS:
            x, cost = solve_cc(m, c, sd, a, which)
            if x is None:
                rows.append({"scope": scope, "alpha": a, "cost_LKR_day": np.inf}); continue
            joint, each = monte_carlo(m, x, sd, rng)
            rows.append({"scope": scope, "alpha": a, "cost_LKR_day": cost,
                         "MC_P_all_requirements_met": joint, "MC_P_protein_met": each["Protein_g"],
                         "MC_min_P_single_nutrient": each.min(), "weakest_nutrient": each.idxmin(),
                         "n_foods": int((x > 1e-6).sum()),
                         "basket_g_day": "; ".join(f"{f} {v * 1000:.0f}" for f, v in zip(m.foods, x) if v > 1e-4)})
            per_nutr.append(each.rename(f"{scope} | alpha={a}"))
    res = pd.DataFrame(rows)
    base = res[res.alpha == 0.5].cost_LKR_day.iloc[0]
    res["cost_increase_%"] = 100 * (res.cost_LKR_day / base - 1)
    res.to_csv(ODIR / "chance_constrained_results.csv", index=False)
    pd.concat(per_nutr, axis=1).T.round(4).to_csv(ODIR / "mc_probability_each_nutrient.csv")

    nom = res[(res.alpha == 0.5)].iloc[0]
    lines = ["H2b  Chance-constrained basket, 2025-09 prices (Monte Carlo 20,000 draws of nutrient contents)",
             f"share of (food, nutrient) CVs from USDA ranges: {(src.values == 'USDA min-max range / 4').mean():.0%}, "
             f"median CV used {np.median(cv.values):.3f}",
             f"nominal LP (alpha=0.5): cost {base:.2f}; P(protein met) {nom.MC_P_protein_met:.3f}; "
             f"P(all met) {nom.MC_P_all_requirements_met:.3f}; weakest {nom.weakest_nutrient} "
             f"{nom.MC_min_P_single_nutrient:.3f}"]
    for _, r in res.iterrows():
        lines.append(f"  {r['scope']:36s} alpha={r['alpha']:.2f}  cost {r['cost_LKR_day']:8.2f} "
                     f"({r['cost_increase_%']:+.1f}%)  P(all) {r['MC_P_all_requirements_met']:.3f}  "
                     f"P(protein) {r['MC_P_protein_met']:.3f}  min single {r['MC_min_P_single_nutrient']:.3f}")
    txt = "\n".join(lines)
    (ODIR / "summary.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
