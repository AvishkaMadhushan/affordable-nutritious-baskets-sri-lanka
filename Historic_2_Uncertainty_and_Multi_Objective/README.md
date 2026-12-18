# Historic development 2: optimisation under uncertainty and with multiple objectives

This folder reproduces **H2** of *2409099_Two_Historic_Developments_Report.pdf* (Sections 6.3–6.5 of the final report):

- robust optimisation (Soyster 1973; Bertsimas & Sim 2004);
- chance constraints (Charnes & Cooper 1959; van de Panne & Popp 1963);
- multi-objective methods (the ε-constraint method of Mavrotas 2009, and NSGA-II of Deb et al. 2002).

H2 takes the classic least-cost LP of Historic 1 and adds uncertainty and a second objective to it. This mirrors how the field developed.

The Sri Lankan basket model (`src/diet.py`, `src/common.py`) is copied unchanged from the Recent 2 implementation: 33 DCS retail foods, USDA SR Legacy nutrients and 17 requirements for one reference adult. All four implementations therefore optimise the same basket.

Every number below comes from the scripts in `src/` running on the data in this folder. Nothing was typed in by hand.

## Folder layout

| Folder | Contents |
|---|---|
| `src/` | the Python scripts (run them from inside `src/`) |
| `data/` | data prepared for this implementation (cached nutrient matrix) |
| `external/` | unchanged copies of the files used from the public source repositories: DCS monthly retail prices (`food-price-forecasting-main`) and the USDA SR Legacy rows for the 32 basket foods (`Least-Cost-Diet-Optimiser-main`, see `SUBSET_NOTE.txt`) |
| `outputs/` | the results reported in the final report: CSV tables, logs, `summary.txt` files and figures |
| `requirements.txt` | Python packages |
| `setup.ps1` / `run_all.ps1` | create the virtual environment / run every script in order |

Everything this implementation needs is inside this folder. It does not read any other folder.

## 1. What is reproduced, and from what

| Exp. | Script | Historic work | Data | What it checks (report section) |
|---|---|---|---|---|
| H2a | `h2_robust.py` | Soyster (1973); Bertsimas & Sim (2004) | same prices; price ranges from historical Sri Lankan price changes | Budget of uncertainty Γ, price of robustness, and a backtest on later real prices that includes the 2022 crisis (§3.2; Table 3 "Price uncertainty", "Evaluation") |
| H2b | `h2_chance.py` | Charnes & Cooper (1959); van de Panne & Popp (1963) | USDA SR Legacy min/max ranges, from `Least-Cost-Diet-Optimiser-main/food_nutrient.csv` | Probabilistic nutrient constraints. Checks the claim that an LP built on average values "falls short about half the time" (§3.1, 3.2) |
| H2c | `h2_pareto.py` | Mavrotas (2009) AUGMECON; Deb et al. (2002) NSGA-II; Koenen, Balvert & Fleuren (2022) | 2022-09 and 2025-09 prices | Pareto front of cost against nutrient shortfall. Exact front vs approximate front (§3.3; Table 3 "Cost–nutrition trade-off") |
| – | `figures.py` | – | the CSVs in `outputs/` | fig3_robust, fig4_chance, fig5_pareto |

## 2. How to run

From this folder, in PowerShell:

```powershell
.\setup.ps1      # once: creates .venv and installs requirements.txt
.\run_all.ps1    # runs every script in order and rewrites outputs/
```

Or run the scripts one by one:

```powershell
cd src
..\.venv\Scripts\python h2_robust.py
..\.venv\Scripts\python h2_chance.py
..\.venv\Scripts\python h2_pareto.py
..\.venv\Scripts\python figures.py
```

- **Run time:** about 65 seconds on an Intel i9-9900K. The LPs are solved with HiGHS (through `scipy.optimize.linprog`) and the cone programs with Clarabel (through cvxpy). NSGA-II uses pymoo.
- **Outputs:** each experiment folder in `outputs/` has its CSV tables and a `summary.txt`.

## 3. Results

### 3.1 H2a: robust baskets with a budget of uncertainty (Soyster; Bertsimas & Sim)

Sources: `outputs/h2_robust/price_of_robustness.csv`, `backtest_summary.csv` and `backtest_all.csv`

**How it works**
- Each price can rise from its current value c̄ᵢ up to c̄ᵢ + ĉᵢ. Here ĉᵢ is the 90th percentile of that food's 3-month price rises over the previous 36 months, using only data known when the basket is planned.
- At most Γ prices rise at the same time. Γ = 0 is the nominal LP, and Γ = 33 is Soyster's model, where every price is at its worst case.
- The optimal value is a cost bound: the amount the household should budget.

**Backtest:** 114 quarterly plans, 2016-01..2025-06. Each basket is planned at month s and then bought unchanged at the real prices of months s+1..s+3.

| Γ | Bound above nominal | Bound broken (all / crisis 2021-10..2022-12) | Mean regret vs best fixed basket (all / crisis) |
|---|---|---|---|
| 0 (nominal LP) | 0% | **71.1% / 80.0%** | **1.89% / 2.11%** |
| 1 | 7.1% | 31.6% / 46.7% | 2.87% / 3.08% |
| 3 | 11.3% | 21.9% / 40.0% | 2.79% / 3.03% |
| 5 | 13.6% | 15.8% / 33.3% | 2.90% / 3.62% |
| 8 | 15.5% | 11.4% / 33.3% | 2.76% / 3.39% |
| 12 | 16.1% | 9.6% / 33.3% | 2.47% / 2.61% |
| 33 (Soyster) | 16.1% | **8.8% / 26.7%** | 2.41% / 2.49% |

**Findings**
- **The nominal LP's cost estimate is unreliable.** The basket planned at today's prices cost more than planned in 71% of quarters, and in 80% during the crisis. A small budget of uncertainty fixes most of this: with Γ = 5 the bound is broken in 16% of quarters, for a 13.6% higher budget.
- **The price of robustness is mostly in the budget, not the basket.** The robust baskets themselves cost only 0–1.5% more than the nominal basket at current prices (`price_of_robustness.csv`). Their realised cost is about the same as the nominal basket's, and their regret is 0.5–1 point higher.
- **Γ stops mattering beyond about 12,** which is roughly the number of foods in the basket. Γ = 20 and 33 give identical plans, and Γ = 12 is almost the same (bound premium 16.09% vs 16.11%). Bertsimas & Sim's point applies: protection only needs to cover the coefficients the solution actually uses, so Soyster's full worst case adds nothing here.
- **In the 2022 crisis no setting held up.** Even the worst-case (Soyster) bound was broken in 27% of crisis quarters, with overruns up to 17.8%. Ranges estimated from the previous 36 months did not anticipate price rises of that size. This is the historic methods' known weakness: the uncertainty set must be chosen well (report §3.5).
- **The a-priori probability bound is very loose.** Bertsimas & Sim's bound exp(−Γ²/2n) is far above the bootstrap violation probability (figure 3). Their bound holds for any symmetric independent distribution, so it is necessarily conservative.

### 3.2 H2b: chance-constrained nutrient requirements (Charnes & Cooper; van de Panne & Popp)

Sources: `outputs/h2_chance/summary.txt`, `chance_constrained_results.csv` and `mc_probability_each_nutrient.csv`. Prices: September 2025. Each solution is checked with 20,000 Monte Carlo draws of the nutrient table.

| Required probability α per nutrient | Cost LKR/day | Cost increase | P(weakest nutrient met) | P(all 17 met together) |
|---|---|---|---|---|
| 0.50 (ordinary LP) | 473.93 | – | 0.496 | 0.014 |
| 0.80 | 533.64 | +12.6% | 0.800 | 0.305 |
| 0.90 | 570.64 | +20.4% | 0.898 | 0.587 |
| 0.95 | 608.62 | +28.4% | 0.949 | 0.812 |
| 0.99 | 682.04 | +43.9% | 0.990 | 0.963 |

- **The historic claim is reproduced for the nutrients that bind.** With average nutrient values, the LP basket meets each binding requirement only about **half the time**: fat 0.500, calcium 0.497, vitamin C 0.503, vitamin A 0.501, niacin 0.498 and B12 0.495. Only 1.4% of draws meet all 17 requirements at once.
- **Protein:** the report's example nutrient is not binding in the Sri Lankan basket, which supplies more than 50 g. Protein is met in 100% of draws, and a protein-only chance constraint (van de Panne & Popp's set-up) changes nothing. Their cattle-feed data is not available, so their numbers are not reproduced.
- **The chance constraints work as designed.** The weakest nutrient is met with probability equal to α at every level, which confirms the second-order-cone deterministic equivalent.
- **Individual constraints are not joint ones.** Even at α = 0.95 per nutrient, all requirements are met together only 81% of the time. This is the difference between individual and joint chance constraints.
- **Reliability is expensive:** 95% per-nutrient reliability costs 28% more.

### 3.3 H2c: cost vs nutrient shortfall, exact and evolutionary Pareto fronts

Sources: `outputs/h2_pareto/summary.txt`, `pareto_fronts.csv`, `front_quality.csv` and `least_bad_baskets.csv`. The second objective is the mean relative shortfall over the 17 minimum requirements, where 0 means a fully adequate diet.

| Method (2025-09) | Distinct efficient points | Hypervolume / exact | IGD | Seconds |
|---|---|---|---|---|
| AUGMECON, 101 budgets (exact) | 101 | 1.000 | 0 | 0.7 |
| Weighted sum, 101 weights | 31 | 0.978 | 0.021 | 0.6 |
| NSGA-II, pop 100 × 400 generations, seeds 1–3 | 100 | 0.976–0.979 | 0.014 | 5.5–7.6 |

The 2022-09 results are similar: weighted sum 0.970, and NSGA-II 0.971–0.980 of the exact hypervolume.

- **The augmented ε-constraint method gives the exact front**, with one distinct efficient point per budget.
- **The weighted sum returns only 30–31 distinct points from 101 weights.** It jumps between corners of the LP and leaves gaps. At the end where all weight is on shortfall, it also returns a *dominated* basket: zero shortfall, but LKR 775 (2022-09) or 742 (2025-09) per day, against 489 and 474 for the cheapest adequate basket (the stray × in figure 5). Mavrotas's augmentation term exists to prevent exactly this kind of weakly efficient solution.
- **NSGA-II** gets close (about 98% of the exact hypervolume) but never reaches it, and it takes about 10 times longer. This reproduces the report's point that evolutionary algorithms give approximate fronts, and are worth using only when the model is non-linear or very large.
- **Least-bad baskets** (Koenen, Balvert & Fleuren 2022), in September 2025:
  - with half the full-adequacy budget (LKR 237/day), the mean shortfall is 12.5%, mostly calcium (80% short), B12 (91%) and riboflavin;
  - with 75% of the budget (LKR 355/day) it is 3.5%, with only calcium and B12 short.
- **The first rupees do the most good.** The first 10% of the budget removes about 0.72 percentage points of shortfall per LKR, and the last 10% only 0.011. This is the "nutrition per rupee" trade-off the report proposes to show households and policy-makers.

### 3.4 Figures (`outputs/figures/`)

| Figure | Shows |
|---|---|
| fig3_robust | price of robustness vs Γ; bootstrap violation probability vs the Bertsimas–Sim bound; backtest |
| fig4_chance | cost and achieved reliability vs α |
| fig5_pareto | exact (AUGMECON), weighted-sum and NSGA-II fronts for 2022-09 and 2025-09 |

## 4. Assumptions

1. **Sri Lankan basket:** the food list, USDA mapping, unit conversions and requirements are exactly those of Development 2 (see the Recent 2 README, section 4).
2. **H2a price ranges** are the 90th percentile of positive 3-month-ahead price changes over a trailing 36-month window. The nominal price is the current price. The bootstrap resamples whole months of joint price changes, so it keeps the correlation between foods.
3. **H2b nutrient variability:**
   - σ = (max − min)/4 from the USDA min/max ranges. That rule treats the range as about ±2σ.
   - Ranges exist for 37% of the food–nutrient pairs. The rest use the median CV of the same nutrient across the other foods. CVs are capped at 0.5, and the median CV used is 0.15.
   - Foods are assumed independent and normally distributed.
4. **H2c shortfall** is relative and capped at 100% per nutrient. Upper nutrient limits, portion caps, group limits and the weight limit stay hard constraints.


## 5. Limitations

- **van de Panne & Popp's cattle-feed data and Bas (2014)'s glycaemic-load diet data** are not in the folder. The chance-constraint and robust methods are reproduced on the Sri Lankan basket, not on their original problems.
- **The H2b distributions are approximate.** USDA ranges are not true standard deviations, and nutrient values within a food are correlated in reality. Reliability figures depend on these assumptions.
- **The H2a backtest** fixes the basket for a quarter with no re-planning. The re-planning comparison is done in the Recent 2 implementation (D4, de Moor et al.).
- **NSGA-II** was run with one setting (population 100, 400 generations). Larger runs would close more of the hypervolume gap.
- **Not reproduced:** goal programming and the joint chance constraint (as opposed to individual chance constraints). The report names both but does not plan to use either in the framework (Table 3).
