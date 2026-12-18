"""
H2c - Multi-objective optimisation: cost against nutrient shortfall (report section 3.3 and Table 3
row "Cost-nutrition trade-off").

Objectives (in the spirit of Koenen, Balvert & Fleuren 2022, a "least-bad" diet when an adequate
diet is unaffordable):
    f1(x) = c^T x                                    basket cost, LKR/day
    f2(x) = (1/J) sum_j max(0, r_j - a_j^T x) / r_j   mean relative shortfall over the J = 17 minimum
                                                     requirements (0 = fully adequate)
Upper nutrient limits, per-food caps, group limits and the weight limit stay hard constraints
(Development 2's diet.py model, unchanged). With shortfall variables s_j the problem is linear.

Methods compared
  * augmented epsilon-constraint, AUGMECON (Mavrotas 2009): lexicographic payoff table, then
        min f2 - eps * (sl / range_f1)   s.t.  f1 + sl = e_k,  sl >= 0
    on a grid of 101 budgets e_k -> exact efficient points (only efficient solutions, no weakly
    efficient ones, which is the point of the augmentation);
  * weighted sum (classic scalarisation) on 101 weights, for comparison;
  * NSGA-II (Deb et al. 2002, pymoo), population 100, 400 generations, 3 seeds -> approximate front.
Quality: hypervolume (both objectives normalised by the exact front's ranges, reference point
(1.1, 1.1)) and IGD to the exact front; run time.

Months: 2022-09 (crisis) and 2025-09. Also reported: the least-bad basket at budgets of 25%, 50%
and 75% of the full-adequacy cost, and the marginal shortfall reduction per extra LKR.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from hcommon import OUT, SEED
from diet import CotD, basket_prices, REQUIREMENTS

ODIR = OUT / "h2_pareto"
N_GRID = 101
NSGA_POP, NSGA_GEN, NSGA_SEEDS = 100, 400, [1, 2, 3]
EPS_AUG = 1e-3


class Shortfall:
    def __init__(self, m: CotD):
        self.m = m
        self.J = [j for j, (_, (_, lo, _)) in enumerate(REQUIREMENTS.items()) if lo is not None]
        self.r = np.array([REQUIREMENTS[m.nutrients[j]][1] for j in self.J], float)
        keep = [k for k, nm in enumerate(m.row_names) if not nm.endswith(">=")]
        self.G = m.A_ub[keep]                  # hard rows: upper limits, groups, weight
        self.g = m.b_ub[keep]

    def f2(self, X):
        sup = X @ self.m.A[:, self.J]
        return np.clip((self.r - sup) / self.r, 0, None).mean(axis=-1)

    def lp(self, c, w1, w2, budget=None, aug=False, rng1=1.0):
        """variables: x (n) | s (J) | sl (1). Returns x, f1, f2."""
        m, n, J = self.m, self.m.n, len(self.J)
        obj = np.concatenate([w1 * c, w2 * np.ones(J) / J, [0.0]])
        A, b = [], []
        # shortfall: -a_j^T x - r_j s_j <= -r_j
        A.append(np.hstack([-m.A[:, self.J].T, -np.diag(self.r), np.zeros((J, 1))])); b.append(-self.r)
        A.append(np.hstack([self.G, np.zeros((self.G.shape[0], J + 1))])); b.append(self.g)
        A_eq = b_eq = None
        if budget is not None:
            A_eq = np.concatenate([c, np.zeros(J), [1.0]])[None, :]; b_eq = [budget]
            if aug:
                obj[-1] = -EPS_AUG / rng1
        bounds = list(zip(m.lb, m.ub)) + [(0, 1)] * J + [(0, None) if budget is not None else (0, 0)]
        res = linprog(obj, A_ub=np.vstack(A), b_ub=np.concatenate(b), A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds, method="highs")
        if res.status != 0:
            raise RuntimeError(res.message)
        x = res.x[:n].clip(0)
        return x, float(c @ x), float(self.f2(x))


def hypervolume_2d(F, ref):
    """F: points to minimise (already normalised). Area dominated w.r.t. ref."""
    P = F[(F[:, 0] <= ref[0]) & (F[:, 1] <= ref[1])]
    P = P[np.argsort(P[:, 0])]
    hv, best2 = 0.0, ref[1]
    for f1, f2 in P:
        if f2 < best2:
            hv += (ref[0] - f1) * (best2 - f2)
            best2 = f2
    return hv


def igd(F, Fref):
    d = np.sqrt(((Fref[:, None, :] - F[None, :, :]) ** 2).sum(-1))
    return float(d.min(axis=1).mean())


def nsga2(sf: Shortfall, c, seed):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize

    class P(Problem):
        def __init__(self):
            super().__init__(n_var=sf.m.n, n_obj=2, n_ieq_constr=len(sf.g), xl=sf.m.lb, xu=sf.m.ub)

        def _evaluate(self, X, out, *a, **k):
            out["F"] = np.column_stack([X @ c, sf.f2(X)])
            out["G"] = X @ sf.G.T - sf.g[None, :]

    res = minimize(P(), NSGA2(pop_size=NSGA_POP), ("n_gen", NSGA_GEN), seed=seed, verbose=False)
    F = np.atleast_2d(res.F)
    return F


def main():
    m = CotD()
    sf = Shortfall(m)
    P = basket_prices()
    fronts, quality, budgets, lines = [], [], [], ["H2c  Cost vs mean nutrient shortfall (Pareto fronts)"]
    for month in ["2022-09-01", "2025-09-01"]:
        c = P.loc[month].values
        lab = month[:7]
        # payoff table (lexicographic)
        x_c, c_min, _ = sf.lp(c, 1.0, 0.0)                 # min cost -> empty basket
        _, _, s_at_cmin = sf.lp(c, 1.0, 1e-9)              # (cost, then shortfall)
        x_s, _, s_min = sf.lp(c, 0.0, 1.0)                 # min shortfall
        x_full, c_full, _ = sf.lp(c, 1e-9, 1.0)            # (shortfall, then cost) -> CotD
        rng1 = c_full - c_min
        t0 = time.perf_counter()
        eps_pts = []
        for e in np.linspace(c_min, c_full, N_GRID):
            x, f1, f2 = sf.lp(c, 0.0, 1.0, budget=e, aug=True, rng1=rng1)
            eps_pts.append((e, f1, f2, x))
        t_eps = time.perf_counter() - t0
        t0 = time.perf_counter()
        ws_pts = []
        for w in np.linspace(0.0, 1.0, N_GRID):
            _, f1, f2 = sf.lp(c, w / max(c_full, 1e-9), (1 - w))
            ws_pts.append((w, f1, f2))
        t_ws = time.perf_counter() - t0
        F_eps = np.array([[p[1], p[2]] for p in eps_pts])
        F_ws = np.unique(np.round(np.array([[p[1], p[2]] for p in ws_pts]), 6), axis=0)
        lo = np.array([c_min, 0.0]); hi = np.array([c_full, s_at_cmin])
        norm_ = lambda F: (F - lo) / (hi - lo)
        hv_ref = hypervolume_2d(norm_(F_eps), (1.1, 1.1))
        for e, f1, f2, x in eps_pts:
            fronts.append({"month": lab, "method": "AUGMECON", "budget": e, "cost": f1, "mean_shortfall": f2})
        for w, f1, f2 in ws_pts:
            fronts.append({"month": lab, "method": "weighted sum", "budget": w, "cost": f1, "mean_shortfall": f2})
        quality.append({"month": lab, "method": "AUGMECON (exact, 101 budgets)", "seed": "-", "n_points": len(F_eps),
                        "distinct_points": len(np.unique(np.round(F_eps, 6), axis=0)),
                        "hypervolume": hv_ref, "HV_ratio_to_exact": 1.0, "IGD": 0.0, "seconds": t_eps})
        quality.append({"month": lab, "method": "weighted sum (101 weights)", "seed": "-", "n_points": N_GRID,
                        "distinct_points": len(F_ws), "hypervolume": hypervolume_2d(norm_(F_ws), (1.1, 1.1)),
                        "HV_ratio_to_exact": hypervolume_2d(norm_(F_ws), (1.1, 1.1)) / hv_ref,
                        "IGD": igd(norm_(F_ws), norm_(F_eps)), "seconds": t_ws})
        for sd in NSGA_SEEDS:
            t0 = time.perf_counter()
            F = nsga2(sf, c, sd)
            t = time.perf_counter() - t0
            hv = hypervolume_2d(norm_(F), (1.1, 1.1))
            quality.append({"month": lab, "method": f"NSGA-II (pop {NSGA_POP}, {NSGA_GEN} gen)", "seed": sd,
                            "n_points": len(F), "distinct_points": len(np.unique(np.round(F, 6), axis=0)),
                            "hypervolume": hv, "HV_ratio_to_exact": hv / hv_ref,
                            "IGD": igd(norm_(F), norm_(F_eps)), "seconds": t})
            for f1, f2 in F:
                fronts.append({"month": lab, "method": f"NSGA-II seed {sd}", "budget": np.nan,
                               "cost": f1, "mean_shortfall": f2})
        # least-bad baskets and marginal value of money
        for share in [0.25, 0.5, 0.75, 1.0]:
            x, f1, f2 = sf.lp(c, 0.0, 1.0, budget=share * c_full, aug=True, rng1=rng1)
            sup = m.A[:, sf.J].T @ x
            short = {m.nutrients[j]: 100 * max(0.0, 1 - sup[k] / sf.r[k]) for k, j in enumerate(sf.J)}
            budgets.append({"month": lab, "budget_share_of_CotD": share, "budget_LKR_day": share * c_full,
                            "mean_shortfall_%": 100 * f2,
                            "nutrients_short_%": "; ".join(f"{k} {v:.0f}" for k, v in short.items() if v > 0.5),
                            "basket_g_day": "; ".join(f"{fd} {v * 1000:.0f}" for fd, v in zip(m.foods, x) if v > 1e-4)})
        Fe = F_eps[np.argsort(F_eps[:, 0])]
        slope = -np.diff(Fe[:, 1]) / np.diff(Fe[:, 0])            # shortfall points per LKR
        lines.append(f"{lab}: CotD {c_full:.2f}, shortfall of empty basket {100 * s_at_cmin:.1f}%, "
              f"marginal gain first 10% of budget {100 * slope[:10].mean():.3f} pp/LKR, last 10% {100 * slope[-10:].mean():.3f} pp/LKR")

    pd.DataFrame(fronts).to_csv(ODIR / "pareto_fronts.csv", index=False)
    q = pd.DataFrame(quality)
    q.round(4).to_csv(ODIR / "front_quality.csv", index=False)
    pd.DataFrame(budgets).round(3).to_csv(ODIR / "least_bad_baskets.csv", index=False)
    lines.append(q.round(4).to_string(index=False))
    (ODIR / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(pd.DataFrame(budgets)[["month", "budget_share_of_CotD", "budget_LKR_day", "mean_shortfall_%",
                                 "nutrients_short_%"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
