"""
H1a - Stigler's diet problem (Stigler 1945) solved with the simplex method (Dantzig 1947/1990).

Historic claims checked (report section 2.1):
  * Stigler's trial-and-error diet costs $39.93 per year (1939 prices).
  * The exact LP optimum found by Laderman's team with the simplex method is $39.69 per year,
    so Stigler was only 24 cents above the true minimum.
  * The problem has 9 nutrient constraints and 77 foods.
  * The LP also gives shadow prices: which nutrients make the diet expensive.

Model (report eq. 1):   min sum_i x_i   s.t.  sum_i a_ij x_i >= r_j  (9 nutrients),  x_i >= 0
x_i = dollars spent per day on food i, a_ij = amount of nutrient j bought with $1 of food i
(Dantzig's 1990 form of Stigler's table), r_j = daily requirement.

Data: Stigler's 77-food table as published in Google OR-Tools' open-source sample
ortools/linear_solver/samples/stigler_diet.py (Apache-2.0), saved unchanged in
data/stigler_src/. It is parsed with ast.literal_eval; the file is never executed.

Two solvers are used:
  1. a textbook two-phase tableau simplex written here (Dantzig's largest-coefficient entering
     rule, with Bland's rule as an anti-cycling fallback), to show the 1947 method itself;
  2. HiGHS (scipy.optimize.linprog) as an independent check, which also returns the duals.
"""
from __future__ import annotations

import ast

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from hcommon import DATA, OUT

ODIR = OUT / "h1_stigler"
SRC = DATA / "stigler_src" / "stigler_diet.py"

# Stigler (1945), p. 311: the diet he found by trial and error, annual quantity and cost (1939).
# These are the figures reported by Stigler and repeated by Dantzig (1990) and Garille & Gass (2001).
STIGLER_DIET = {
    "Wheat Flour (Enriched)": ("370 lb", 13.33),
    "Evaporated Milk (can)":  ("57 cans", 3.84),
    "Cabbage":                ("111 lb", 4.11),
    "Spinach":                ("23 lb", 1.85),
    "Navy Beans, Dried":      ("285 lb", 16.80),
}
STIGLER_ANNUAL = 39.93
DANTZIG_ANNUAL = 39.69


def load_stigler():
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("nutrients", "data"):
                found[node.targets[0].id] = ast.literal_eval(node.value)
    nutrients = pd.DataFrame(found["nutrients"], columns=["nutrient", "min_daily"])
    cols = ["commodity", "unit", "price_cents_1939"] + list(nutrients.nutrient)
    foods = pd.DataFrame(found["data"], columns=cols)
    return foods, nutrients


def simplex_min_geq(c, A, b, max_iter=5000, tol=1e-9):
    """Two-phase tableau simplex for  min c^T x  s.t. A x >= b, x >= 0  (b >= 0).
    Standard form: A x - s + a = b with surplus s and artificial a.
    Entering variable: most negative reduced cost (Dantzig's rule); after 50 non-improving
    pivots it switches to Bland's rule to avoid cycling. Returns x, objective, pivot log."""
    m, n = A.shape
    # columns: x (n) | s (m) | a (m) | rhs
    T = np.zeros((m, n + 2 * m + 1))
    T[:, :n] = A
    T[:, n:n + m] = -np.eye(m)
    T[:, n + m:n + 2 * m] = np.eye(m)
    T[:, -1] = b
    basis = list(range(n + m, n + 2 * m))
    log = []

    def run(cost, allowed, phase):
        nonlocal T, basis
        stall, last = 0, None
        for it in range(max_iter):
            cb = cost[basis]
            z = cb @ T[:, :-1]
            red = cost - z                               # reduced costs
            red[~allowed] = 0.0
            obj = cb @ T[:, -1]
            if last is not None and obj >= last - 1e-12:
                stall += 1
            else:
                stall = 0
            last = obj
            cand = np.where(red < -tol)[0]
            if cand.size == 0:
                return
            e = cand[0] if stall > 50 else cand[np.argmin(red[cand])]
            col = T[:, e]
            pos = col > tol
            if not pos.any():
                raise RuntimeError("unbounded")
            ratios = np.full(m, np.inf)
            ratios[pos] = T[pos, -1] / col[pos]
            r = int(np.argmin(ratios))
            T[r] /= T[r, e]
            for i in range(m):
                if i != r:
                    T[i] -= T[i, e] * T[r]
            log.append({"phase": phase, "pivot": len(log) + 1, "entering_col": int(e),
                        "leaving_col": int(basis[r]), "objective_before": float(obj)})
            basis[r] = e
        raise RuntimeError("iteration limit")

    # Phase I: minimise the sum of artificials
    c1 = np.zeros(n + 2 * m); c1[n + m:] = 1.0
    run(c1, np.ones(n + 2 * m, bool), 1)
    if c1[basis] @ T[:, -1] > 1e-7:
        raise RuntimeError("infeasible")
    # Phase II: original cost, artificials barred from entering
    c2 = np.zeros(n + 2 * m); c2[:n] = c
    allowed = np.ones(n + 2 * m, bool); allowed[n + m:] = False
    run(c2, allowed, 2)
    x = np.zeros(n + 2 * m)
    x[basis] = T[:, -1]
    return x[:n], float(c @ x[:n]), pd.DataFrame(log)


def main():
    foods, nutr = load_stigler()
    names = list(nutr.nutrient)
    A = foods[names].astype(float).values.T           # 9 x 77, nutrient per $1
    r = nutr.min_daily.astype(float).values
    c = np.ones(A.shape[1])
    foods.to_csv(ODIR / "stigler_foods_1939.csv", index=False)

    # 1) textbook simplex
    x_s, obj_s, log = simplex_min_geq(c, A, r)
    log.to_csv(ODIR / "simplex_pivot_log.csv", index=False)

    # 2) HiGHS check + duals (shadow prices)
    res = linprog(c, A_ub=-A, b_ub=-r, bounds=(0, None), method="highs")
    assert res.status == 0
    x_h, obj_h = res.x, float(res.fun)
    shadow = -res.ineqlin.marginals                     # $/day per unit of requirement

    sol = pd.DataFrame({"commodity": foods.commodity, "unit": foods.unit,
                        "dollars_per_day_simplex": x_s, "dollars_per_day_highs": x_h})
    sol["annual_dollars_highs"] = sol.dollars_per_day_highs * 365
    sol = sol[(sol.dollars_per_day_highs > 1e-9) | (sol.dollars_per_day_simplex > 1e-9)]
    sol.to_csv(ODIR / "lp_optimal_diet.csv", index=False)

    # Stigler's own diet, evaluated on the same table
    x_st = np.zeros(len(foods))
    for k, (_, annual) in STIGLER_DIET.items():
        i = foods.index[foods.commodity == k]
        assert len(i) == 1, k
        x_st[i[0]] = annual / 365.0
    supply = pd.DataFrame({
        "nutrient": names, "requirement": r,
        "Stigler_1945_diet": A @ x_st, "LP_optimum": A @ x_h})
    supply["Stigler_pct_of_req"] = 100 * supply.Stigler_1945_diet / r
    supply["LP_pct_of_req"] = 100 * supply.LP_optimum / r
    supply["shadow_price_$_per_year_per_unit"] = shadow * 365
    supply["binding_in_LP"] = np.isclose(supply.LP_optimum, r, rtol=1e-7)
    supply.to_csv(ODIR / "nutrient_supply_and_shadow_prices.csv", index=False)

    annual_lp = obj_h * 365
    annual_simplex = obj_s * 365
    stigler_eval = x_st.sum() * 365
    lines = [
        "H1a  Stigler diet problem (1939 prices, US dollars)",
        f"foods: {A.shape[1]}, nutrient constraints: {A.shape[0]}",
        f"textbook simplex optimum : ${obj_s:.6f}/day = ${annual_simplex:.2f}/year  "
        f"(pivots: phase I {int((log.phase == 1).sum())}, phase II {int((log.phase == 2).sum())})",
        f"HiGHS optimum            : ${obj_h:.6f}/day = ${annual_lp:.2f}/year",
        f"Dantzig (1990) reported  : ${DANTZIG_ANNUAL:.2f}/year  -> difference ${annual_lp - DANTZIG_ANNUAL:+.2f}",
        f"Stigler (1945) diet      : ${stigler_eval:.2f}/year (reported ${STIGLER_ANNUAL:.2f}); "
        f"min % of requirement met = {supply.Stigler_pct_of_req.min():.1f}%",
        f"Stigler's excess over the LP optimum: ${stigler_eval - annual_lp:.2f}/year "
        f"(historic claim: 24 cents above Dantzig's $39.69)",
        "LP diet: " + "; ".join(f"{rw.commodity} ${rw.annual_dollars_highs:.2f}/yr"
                                for rw in sol.itertuples() if rw.dollars_per_day_highs > 1e-9),
        "binding nutrients (shadow price $/year per unit): " + "; ".join(
            f"{rw.nutrient} {rw._7:.4f}" for rw in supply.itertuples() if rw.binding_in_LP),
        "nutrients over-supplied by the LP diet (Garille & Gass 2001): " + "; ".join(
            f"{rw.nutrient} {rw.LP_pct_of_req:.0f}%" for rw in supply.itertuples() if rw.LP_pct_of_req > 101),
    ]
    txt = "\n".join(lines)
    (ODIR / "summary.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
