"""
H1b - Least-cost LP as an affordability measure, on Sri Lankan retail prices 2013-2025
(report section 2.3 and Table 3 rows "Core basket model" and "Benchmarks").

  * CoNA - Cost of Nutrient Adequacy (Masters et al. 2018; Bai et al. 2021): the least-cost LP of
    eq. (1) over the 33 Sri Lankan foods and 17 requirements (Development 2's diet.py, unchanged).
  * CoCA - Cost of Caloric Adequacy (Bai et al. 2021): the cheapest way to buy the energy norm
    only (2030 kcal), with no other nutrient and no portion limits.
  * CoNA / CoCA ratio, compared with Bai et al.'s 177-country average of 2.66.
  * Benchmark with Udari et al. (2024): 2022 nutritious diet LKR 1,707/day and energy-only diet
    LKR 468/day for a four-person household (the report's figures), i.e. about LKR 427 and 117
    per person per day.
  * Basket size (number of foods), compared with Parlesak et al. (2016): 12 foods in Copenhagen.

Outputs: outputs/h1_srilanka/*.csv, summary.txt
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from hcommon import OUT
from diet import CotD, basket_prices, REQUIREMENTS                 # Development 2 model, unchanged

ODIR = OUT / "h1_srilanka"
UDARI_2022_HH4 = {"nutritious": 1707.0, "energy_only": 468.0}      # LKR/day, household of four
BAI_RATIO = 2.66
PARLESAK_N_FOODS = 12


def main():
    P = basket_prices()
    m = CotD()
    kcal = m.A[:, m.nutrients.index("Energy_kcal")]                  # kcal per kg
    e_req = REQUIREMENTS["Energy_kcal"][1]
    rows = []
    for t in P.index:
        c = P.loc[t].values
        x, cona, duals = m.solve(c, duals=True)
        # CoCA: min c^T x s.t. kcal^T x >= 2030, x >= 0 -> cheapest kcal source only
        cpk = np.where(kcal > 0, c / kcal, np.inf)
        j = int(np.argmin(cpk))
        coca = float(cpk[j] * e_req)
        rows.append({"month": t, "CoNA_LKR_day": cona, "CoCA_LKR_day": coca,
                     "CoNA_over_CoCA": cona / coca, "CoCA_food": m.foods[j],
                     "n_foods_in_CoNA": int((x > 1e-6).sum()),
                     "n_binding_nutrient_rows": int(sum(1 for k, v in duals.items()
                                                        if abs(v) > 1e-9 and not k.startswith(("group", "weight"))))})
    df = pd.DataFrame(rows).set_index("month")
    df.to_csv(ODIR / "cona_coca_monthly.csv")
    ann = df.groupby(df.index.year).agg(CoNA_LKR_day=("CoNA_LKR_day", "mean"), CoCA_LKR_day=("CoCA_LKR_day", "mean"),
                                        ratio_mean=("CoNA_over_CoCA", "mean"), n_foods_mean=("n_foods_in_CoNA", "mean"))
    ann.round(3).to_csv(ODIR / "cona_coca_annual.csv")

    y22 = ann.loc[2022]
    bench = pd.DataFrame([
        {"measure": "Nutritious / nutrient-adequate diet", "this_model_LKR_person_day_2022": y22.CoNA_LKR_day,
         "Udari_2024_LKR_person_day_2022": UDARI_2022_HH4["nutritious"] / 4},
        {"measure": "Energy-only diet", "this_model_LKR_person_day_2022": y22.CoCA_LKR_day,
         "Udari_2024_LKR_person_day_2022": UDARI_2022_HH4["energy_only"] / 4},
        {"measure": "Ratio nutritious / energy-only", "this_model_LKR_person_day_2022": y22.CoNA_LKR_day / y22.CoCA_LKR_day,
         "Udari_2024_LKR_person_day_2022": UDARI_2022_HH4["nutritious"] / UDARI_2022_HH4["energy_only"]},
    ])
    bench["difference_%"] = 100 * (bench.this_model_LKR_person_day_2022 / bench.Udari_2024_LKR_person_day_2022 - 1)
    bench.round(3).to_csv(ODIR / "benchmark_udari_2022.csv", index=False)

    lines = [
        "H1b  Least-cost LP on Sri Lankan DCS retail prices (one reference adult, LKR/day)",
        f"months solved: {len(df)} ({df.index.min():%Y-%m} .. {df.index.max():%Y-%m}), all feasible: {np.isfinite(df.CoNA_LKR_day).all()}",
        f"CoNA 2022 mean {y22.CoNA_LKR_day:.1f} vs Udari et al. 2022 {UDARI_2022_HH4['nutritious'] / 4:.1f} per person "
        f"({bench['difference_%'][0]:+.1f}%)",
        f"CoCA 2022 mean {y22.CoCA_LKR_day:.1f} vs Udari et al. energy-only {UDARI_2022_HH4['energy_only'] / 4:.1f} per person "
        f"({bench['difference_%'][1]:+.1f}%)",
        f"CoNA/CoCA: mean over all months {df.CoNA_over_CoCA.mean():.2f} (range {df.CoNA_over_CoCA.min():.2f}-"
        f"{df.CoNA_over_CoCA.max():.2f}); 2022 {y22.CoNA_LKR_day / y22.CoCA_LKR_day:.2f}; "
        f"Bai et al. 177-country mean {BAI_RATIO}; Udari 2022 {UDARI_2022_HH4['nutritious'] / UDARI_2022_HH4['energy_only']:.2f}",
        f"cheapest energy source: " + ", ".join(f"{k} {v} months" for k, v in df.CoCA_food.value_counts().items()),
        f"foods in the least-cost basket: median {df.n_foods_in_CoNA.median():.0f} (range {df.n_foods_in_CoNA.min()}-"
        f"{df.n_foods_in_CoNA.max()}) of 33; Parlesak et al. Copenhagen basket: {PARLESAK_N_FOODS}",
    ]
    txt = "\n".join(lines)
    (ODIR / "summary.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
