# Historic development 1: the diet problem and least-cost linear programming

This folder reproduces **H1** of *2409099_Two_Historic_Developments_Report.pdf* (Sections 6.1–6.2 of the final report): Stigler's (1945) diet problem, Dantzig's simplex method (1947/1990), and the cost-of-diet affordability measures that came from it.

The Sri Lankan basket model (`src/diet.py`, `src/common.py`) is copied unchanged from the Recent 2 implementation: 33 DCS retail foods, USDA SR Legacy nutrients and 17 requirements for one reference adult. All four implementations therefore optimise the same basket.

Every number below comes from the scripts in `src/` running on the data in this folder. Nothing was typed in by hand.

## Folder layout

| Folder | Contents |
|---|---|
| `src/` | the Python scripts (run them from inside `src/`) |
| `data/` | data prepared for this implementation (cached nutrient matrix, and Stigler's 1939 table from Google OR-Tools in `data/stigler_src/`) |
| `external/` | unchanged copies of the files used from the public source repositories: DCS monthly retail prices (`food-price-forecasting-main`) and the USDA SR Legacy rows for the 32 basket foods (`Least-Cost-Diet-Optimiser-main`, see `SUBSET_NOTE.txt`) |
| `outputs/` | the results reported in the final report: CSV tables, logs, `summary.txt` files and figures |
| `requirements.txt` | Python packages |
| `setup.ps1` / `run_all.ps1` | create the virtual environment / run every script in order |

Everything this implementation needs is inside this folder. It does not read any other folder.

## 1. What is reproduced, and from what

| Exp. | Script | Historic work | Data | What it checks (report section) |
|---|---|---|---|---|
| H1a | `h1_stigler.py` | Stigler (1945); Dantzig (1990); Garille & Gass (2001) | Stigler's 77-food, 9-nutrient table at 1939 prices, from Google OR-Tools' open-source sample `stigler_diet.py` (Apache-2.0), saved unchanged in `data/stigler_src/` | Stigler's diet costs $39.93/yr. The simplex optimum is $39.69/yr. Shadow prices. Over-supply of some nutrients (§2.1, 2.2, 2.4) |
| H1b | `h1_srilanka.py` | Cost of the Diet / CoNA (Masters et al. 2018; Bai et al. 2021); Udari et al. (2024); Parlesak et al. (2016) | DCS monthly retail prices 2013-01..2025-09 | Least-cost LP as an affordability measure, with the Sri Lankan benchmark (§2.3; Table 3 "Core basket model", "Benchmarks") |
| – | `figures.py` | – | the CSVs in `outputs/` | fig1_stigler, fig2_cona_coca |

## 2. How to run

From this folder, in PowerShell:

```powershell
.\setup.ps1      # once: creates .venv and installs requirements.txt
.\run_all.ps1    # runs every script in order and rewrites outputs/
```

Or run the scripts one by one:

```powershell
cd src
..\.venv\Scripts\python h1_stigler.py
..\.venv\Scripts\python h1_srilanka.py
..\.venv\Scripts\python figures.py
```

- **Run time:** about 10 seconds on an Intel i9-9900K. The LPs are solved with HiGHS (through `scipy.optimize.linprog`) and with the textbook simplex written in `h1_stigler.py`.
- **Outputs:** each experiment folder in `outputs/` has its CSV tables and a `summary.txt`.

## 3. Results

### 3.1 H1a: Stigler's diet problem solved with the simplex method

Sources: `outputs/h1_stigler/summary.txt`, `lp_optimal_diet.csv` and `nutrient_supply_and_shadow_prices.csv`

| | Annual cost (1939 $) | Source |
|---|---|---|
| Stigler's trial-and-error diet, evaluated on the table | **39.93** | matches Stigler's reported $39.93 |
| Textbook two-phase simplex (written in `h1_stigler.py`, Dantzig's entering rule) | **39.66** | 12 phase-I and 12 phase-II pivots |
| HiGHS (independent check) | **39.66** | same solution |
| Laderman's 1947 hand computation (Dantzig 1990) | 39.69 | the report's figure |

- **The historic result is reproduced.** The simplex optimum is $39.66/yr, 3 cents below the hand-computed $39.69. That gap is consistent with rounding in a calculation done on desk calculators. Stigler's own diet is $0.27/yr above the optimum; the report quotes 24 cents against $39.69.
- **The two diets use almost the same foods.** The LP diet is wheat flour $10.77, beef liver $0.69, cabbage $4.09, spinach $1.83 and dried navy beans $22.28 per year. Stigler used the same foods, but evaporated milk instead of liver.
- **Stigler's diet is about 0.2% short on calories.** It supplies 99.8% of the calorie requirement. This is a rounding effect of his published annual quantities, and it shows his diet was a near-optimal guess, not an exact one.
- **Shadow prices** show what makes the diet expensive. The binding constraints are calories, calcium, vitamin A, riboflavin (B2) and vitamin C (figure 1). Riboflavin has the largest cost impact: shadow price × requirement ≈ $16/yr.
- **Over-supply (Garille & Gass 2001):** the optimal diet supplies 504% of iron, 229% of thiamin, 211% of protein and 152% of niacin. This is a limitation of the classic model that the report points out.

### 3.2 H1b: least-cost LP as an affordability measure, Sri Lanka 2013–2025

Sources: `outputs/h1_srilanka/summary.txt`, `cona_coca_monthly.csv`, `cona_coca_annual.csv` and `benchmark_udari_2022.csv`

| 2022, LKR per person per day | This model | Udari et al. (2024) | Difference |
|---|---|---|---|
| Nutritious diet (CoNA) | 428.1 | 426.8 (1,707 per household of four) | **+0.3%** |
| Energy-only diet (CoCA) | 104.9 | 117.0 (468 per household of four) | −10.3% |
| Ratio nutritious / energy-only | 4.08 | 3.65 | +11.8% |

- **The LP is feasible in all 153 months.** Its cost of a nutrient-adequate diet for 2022 is within 0.3% of Udari et al.'s crisis-year estimate. That match is partly coincidence: they used weekly prices for 86 foods in 25 districts and a household of four, and this model uses 33 national foods and one reference adult. It still shows that the model is in the right range.
- **The ratio of nutrient cost to calorie cost** averages **4.22** over all months (range 3.20–7.68). That is above Bai et al.'s 177-country mean of 2.66. In Sri Lanka the cheapest calories (kekulu rice in 110 months, wheat flour in 41) are very cheap compared with the cost of calcium, B12 and fat.
- **The least-cost basket has about 10 foods** (median 10, range 9–14, out of 33), close to Parlesak et al.'s 12-food Copenhagen basket. This is the monotony problem the report describes.

### 3.3 Figures (`outputs/figures/`)

| Figure | Shows |
|---|---|
| fig1_stigler | Stigler's diet vs the simplex optimum, as % of each requirement; binding nutrients and their shadow prices |
| fig2_cona_coca | CoNA and CoCA per month, with the Udari et al. 2022 benchmark; the CoNA/CoCA ratio vs Bai et al. |

## 4. Assumptions

1. **Stigler's data** is the 77-food table in Dantzig's "nutrients per dollar" form, as published in OR-Tools. Stigler's own diet uses the annual dollar amounts he reported: wheat flour $13.33, evaporated milk $3.84, cabbage $4.11, spinach $1.85 and dried navy beans $16.80.
2. **Sri Lankan basket:** the food list, USDA mapping, unit conversions and requirements are exactly those of Development 2 (see the Recent 2 README, section 4).
3. **CoCA** is the cheapest way to buy 2,030 kcal from the 33 foods, with no other constraints, as in Bai et al. (2021). Udari et al.'s household figures are divided by four to get a per-person figure, which ignores differences in age and sex.

## 5. Limitations

- **Laderman's 1947 calculation** cannot be repeated exactly. The 3-cent difference from $39.69 is attributed to hand rounding in the original, not tested.
- **The Udari et al. comparison** uses only the two headline figures quoted in the report. Their district-level data is not available.

## Local data and execution

The required data/ and external/ files must be obtained
from the approved coursework package and placed in their
original folder structure.

Third-party materials pending redistribution permission
are not included in this GitHub snapshot.

After setting up the environment and running the experiments,
execute the verification script:

    py -3.12 verify_results.py

The verification script requires the generated outputs/
directory.