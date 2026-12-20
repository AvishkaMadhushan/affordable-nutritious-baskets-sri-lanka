# Recent Development 2 — Disruption-Aware Analysis of Healthy Diet Affordability

Google Colab version of the submitted Recent 2 implementation (CM4604, Group 25; final report §7.3–7.4).
One notebook, [`Recent2_Disruption_Aware_Diet_Affordability.ipynb`](Recent2_Disruption_Aware_Diet_Affordability.ipynb), runs the same code as the submitted scripts
(`diet.py`, `d1_affordability.py`, `d2_bst.py`, `d3_price_shocks.py`, `d4_robust.py`, `d5_figures.py`) with the same data and settings, and checks its results against the submitted outputs.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AvishkaMadhushan/affordable-nutritious-baskets-sri-lanka/blob/main/Recent_2_Disruption_Aware_Diet_Affordability/Recent2_Disruption_Aware_Diet_Affordability.ipynb)

## How to run

**Google Colab** (no Google Drive needed):
1. Open the notebook with the badge. For a private repository use *File → Open notebook → GitHub*, tick *Include private repos* and sign in.
2. *Runtime → Run all*.
3. The data are downloaded from [`data/`](data/). While the repository is private GitHub refuses anonymous downloads, so the notebook opens an upload box:
   select the requested file from `data/` (and from `reference_outputs/` for the final check) after downloading it from GitHub.
4. Results are written to `outputs/` and zipped as `recent2_outputs.zip`.

Run time: D1–D3 about 5 minutes; D4 (39 plans × 5 Ω × 500 scenarios) about 45 minutes on 4 CPU cores, about 1–1.5 hours on the free 2-core Colab CPU.
For a quick run set `D4_SCENARIOS = 100` (about 15–20 minutes); only D4's scenario columns change, all other results stay the same.

**Locally:** Python 3.10+ with `numpy pandas scipy cvxpy clarabel matplotlib openpyxl joblib`; open the notebook inside this folder.

## What is reproduced

| Part | Method | Source | Report |
|---|---|---|---|
| Model | Cost of the Diet LP, Koenen et al. (2024) eqs. 1–7: 33 foods, 17 nutrient bounds, servings 0–3 per food, ≤ 15 servings per food group, ≤ 2000 g/day | Koenen et al. (2024) | §6 |
| D1 | Monthly CotD 2013–2025 in LKR and USD, spending by food group, limiting nutrients (shadow prices) | Wallingford et al. (2024); SOFI (2025) | §7.3, Fig. 15 |
| D2 | Binary search tree, depth 5, subset cost increase ≥ 5 % or infeasible, for 2019-09, 2022-09, 2025-09 | Koenen et al. (2024) | §7.3 |
| D3 | S1 single-food shocks, S2 group shocks, S3 uniform +10 %, S4 exit prices, S5 unavailability + 25 % inflation | report Table 3 | §7.3 |
| D4 | NO / RO / Pareto-robust plans, ellipsoidal set, 3-month folding horizon with per = 0, 0.1, 0.25, 0.5, free; 39 quarterly plans 2016–2025; 500 scenarios | de Moor et al. (2024) | §7.4, Fig. 17 |

## Results (this run vs the submitted run)

The notebook's last section recomputes these numbers and compares them with `reference_outputs/` (the submitted run). All 14 match;
the full CSV files agree to rounding (largest difference 0.01).

| Result | Submitted run | This notebook |
|---|---|---|
| D1 CotD, Sep 2025 (LKR/adult/day) | 473.93 | 473.93 |
| D1 CotD change in 2022 | +76.6 % | +76.6 % |
| D1 peak CotD | 521.0 (2024-01) | 521.0 (2024-01) |
| D1 limiting nutrients in 100 % of months | fat, calcium, niacin, B12 | fat, calcium, niacin, B12 |
| D2 indispensable sets 2019-09 / 2022-09 / 2025-09 | 33 / 32 / 24 | 33 / 32 / 24 |
| D2 tree nodes 2025-09 | 3,998 | 3,998 |
| D2 milk powder | infeasible without it | infeasible without it |
| D3 milk powder price +50 %, 2025 | +18.9 % | +18.9 % |
| D3 okra unavailable + 25 % on other foods, 2025 | +44.5 % | +44.5 % |
| D4 mean regret, fixed commitments: NO / RO Ω=0.5 / RO Ω=3 | 1.08 / 0.98 / 2.40 % | 1.08 / 0.98 / 2.40 % |
| D4 mean regret, free monthly re-planning | 0.00 % | 0.00 % |
| D4 500-scenario worst case, RO Ω=1, fixed (LKR, 3 months) | 877.99 | 877.99 |

## Files

```
Recent_2_Disruption_Aware_Diet_Affordability/
  README.md
  Recent2_Disruption_Aware_Diet_Affordability.ipynb
  data/               input data (see data/DATA_SOURCES.md)
  reference_outputs/  outputs of the submitted run (unchanged), used by the final check
  outputs/            outputs of this notebook's reference run: affordability/, bst/, shocks/, robust/, figures/
```

## Assumptions and limitations

The same as the submitted code (final report §8.2): one reference adult; USDA nutrient values; portion size = cap/3 and w = 2000 g/day;
D4 covariance from 36 months of price changes with random-walk scaling and nominal future price = current price.
Koenen et al.'s Nigeria data and de Moor et al.'s Syria data are not used, so their methods are applied to Sri Lankan data; de Moor's ARO is not implemented;
zero regret with free monthly re-planning assumes known prices and free changes; CotD is a cost floor, not an affordability measure (no income data).
