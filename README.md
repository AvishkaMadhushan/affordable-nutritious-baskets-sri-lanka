# implementation code

This folder holds the full implementation part of the coursework (Task 5). It has four independent
folders, one for each development described in the final report. Each folder holds its own code, data,
the required third-party source files, and the results quoted in the report. Each folder runs independently.

| Folder | Development | Experiments | Report sections | Run time* |
|---|---|---|---|---|
| [Historic_1_Least_Cost_Diet_LP](Historic_1_Least_Cost_Diet_LP/README.md) | Historic 1: the diet problem and least-cost LP (Stigler 1945, Dantzig 1947/1990, CoNA) | H1a, H1b | 6.1–6.2 | ≈ 12 s |
| [Historic_2_Uncertainty_and_Multi_Objective](Historic_2_Uncertainty_and_Multi_Objective/README.md) | Historic 2: robust, chance-constrained and multi-objective optimisation (Soyster, Bertsimas & Sim, Charnes & Cooper, Mavrotas, NSGA-II) | H2a, H2b, H2c | 6.3–6.5 | ≈ 70 s |
| [Recent_1_ML_Forecasting_and_Decision_Focused_Learning](Recent_1_ML_Forecasting_and_Decision_Focused_Learning/README.md) | Recent 1: ML price forecasting and decision-focused learning (Zhang 2024, Ranaweera 2023, Mandi 2024) | E1–E5 | 7.1–7.2 | ≈ 1.5 h (E4 alone 62–67 min) |
| [Recent_2_Disruption_Aware_Diet_Affordability](Recent_2_Disruption_Aware_Diet_Affordability/README.md) | Recent 2: disruption-aware diet affordability (Koenen 2024, de Moor 2024) | D1–D4 | 7.3–7.4 | ≈ 20 min |

\*Intel i9-9900K (16 threads), NVIDIA GTX 1660 Ti, Windows 11, Python 3.12; approximate times from the reported runs (report Appendix A and VERIFICATION.md). Actual times depend on hardware and system load.

## How to run one implementation

Each folder works the same way. You need Python 3.12 (the `py` launcher) on Windows. In PowerShell, from inside the folder:

```powershell
.\setup.ps1      # once: creates virtual environment(s) and installs dependencies
.\run_all.ps1    # runs every script in order and rewrites outputs/
```

PowerShell may block local scripts. If you trust the submitted scripts, allow them for the current window only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

**Requirements.** Windows 10/11 with PowerShell, Python 3.12 with the `py` launcher, internet access for
the first `setup.ps1`, and about 10 GB of free disk (the Recent 1 environment alone is about 5 GB, and E4 writes
checkpoints while it runs). Without an NVIDIA GPU, change `cu126` to `cpu` in Recent 1's `setup.ps1`.
Recent 1 also creates a separate `.venv_knapsack` for E4. The repository-based multivariate LSTM
uses CUDA when available and falls back to CPU otherwise.

**Smaller computers.** Some scripts run up to 14 jobs in parallel. Set fewer before `run_all.ps1`, for example
`$env:CM_JOBS = 4` (E1, E3, D2, D4) and `$env:KNAP_JOBS = 4` (E4). Reducing the number of workers mainly changes the runtime. Minor numerical differences may occur across
computing environments; the D2 check with four jobs reproduced its non-timing results.

**Exact versions.** `requirements.txt` gives version ranges. If an install fails, `requirements_tested.txt` (and
`requirements_tested_knapsack.txt` in Recent 1) lists the exact versions from our working run (`pip freeze`).

**Incomplete runs.** If any Knapsack run in E4 fails (for example because the disk is full), the script stops with
an error and preserves the saved complete Knapsack results; the partial table is written as
`knapsack_cap60_results_INCOMPLETE.csv`. Because `run_all.ps1` stops on an error, subsequent scripts
will not run automatically after an E4 failure.

The README in each folder lists the scripts, what each experiment reproduces, the results, the assumptions and the limitations.

## Common structure

```
<implementation>/
  README.md          what is reproduced, how to run, results, assumptions, limitations
  setup.ps1          creates the virtual environment(s)
  run_all.ps1        runs every script in order
  requirements.txt   Python packages (version ranges)
  requirements_tested.txt  exact versions from our working run
  src/               Python scripts (run from inside src/)
  data/              data prepared for this implementation
  external/          third-party files used from the source repositories
  outputs/           CSV results, logs, summaries and figures used in the report
```

## Shared basket model

The Sri Lankan basket experiments use a common least-cost optimisation framework based on 33 foods,
monthly retail prices from the Department of Census and Statistics (2013-01 to 2025-09), USDA SR Legacy
nutrient values and 17 nutrient requirements for one reference adult. The objective is to minimise
daily food cost while satisfying the model's nutrition and quantity constraints.

The model is implemented in `diet.py` (Historic 1, Historic 2 and Recent 2) or `basket.py` (Recent 1).
These models use the same food and nutrient data, but Recent 1's LP does not explicitly include the
food-group and total-weight constraints used in `diet.py`. The saved optimal monthly costs agree
across all 153 months within numerical precision. This does not mean the feasible regions are
identical for every price or disruption scenario.

H1a uses Stigler's historical 77-food, nine-nutrient dataset; E2 uses weekly vegetable price data;
and E4 uses the original Knapsack benchmark dataset. These experiments are separate from the
33-food basket LP. Each implementation is self-contained and does not depend on another folder.

The observed price data are real. Estimated uncertainty parameters, imputed nutrient variability
and simulated scenarios are used where required by the uncertainty experiments. These are not
additional observed price records.

## Data and code sources

| Source | Used for | Where it is copied / licence |
|---|---|---|
| food-price-forecasting (GitHub) | DCS monthly retail prices; feature engineering and model runners (Recent 1) | `external/food-price-forecasting-main` |
| SL-Vegetable-Price-Forecaster (GitHub) | HARTI weekly vegetable prices with weather and diesel inputs (Recent 1, E2) | `external/SL-Vegetable-Price-Forecaster-Org-main` |
| predopt-benchmarks (Mandi et al. 2024, GitHub, MIT licence) | DFL layers and the Knapsack benchmark (Recent 1, E3–E4) | `external/predopt-benchmarks-main` |
| Least-Cost-Diet-Optimiser (GitHub) | USDA SR Legacy nutrient tables | `external/Least-Cost-Diet-Optimiser-main` (32 distinct USDA food records mapped to our 33 basket foods; see `SUBSET_NOTE.txt`) |
| robust-and-adaptive-supply-chain-optimization (GitHub) | Read as a reference for the robust models in Recent 2 (D4) | Not included: its licence restricts redistribution |
| Google OR-Tools `stigler_diet.py` (Apache-2.0) | Stigler's 1939 food table (Historic 1) | `data/stigler_src/` |

**Licences and attribution.** predopt-benchmarks is MIT (its LICENSE file is included) and the OR-Tools
sample is Apache-2.0. The food-price-forecasting, SL-Vegetable-Price-Forecaster and
Least-Cost-Diet-Optimiser archives (main-branch ZIPs, downloaded December 2026) contain no licence file.
Their sources are credited and the retained files are provided for this academic reproduction.
No claim is made that attribution or academic use alone grants redistribution permission; the
relevant permissions should be checked before further distribution. The restricted de Moor et al.
repository is not included.

Original data: Department of Census and Statistics Sri Lanka (retail prices), HARTI (vegetable prices)
and USDA FoodData Central SR Legacy (food composition).

The retained third-party source code files are unchanged. The USDA data files are filtered to the 32
required food records, with columns retained unchanged, as explained in `SUBSET_NOTE.txt`. Adaptations
are implemented in our own scripts or wrappers and documented in the script headers and the README
of the folder that uses them.

## Check of this folder

Before submission, each implementation was copied to a separate test location, with its saved
`outputs/` removed before rerunning the scripts. Regenerated CSVs were compared with the submitted
results using a relative numerical tolerance of 1e-6 and exact comparison of text columns.

The recorded verification compared 65 CSV files: 61 matched and four differed only in runtime
columns. Runtime measurements vary with system load. Minor floating-point differences may occur
on different environments.

During a subsequent Recent 1 run, 31 of 100 Knapsack runs failed because insufficient disk space
was available. The remaining 69 runs matched the complete earlier run in all non-timing columns.
E1, E2, E3 and E5 also reproduced the saved results within numerical precision. The original
complete Knapsack results were preserved. The current E4 script includes an incomplete-run
check to prevent partial results from overwriting the complete results.

The verification was performed on our tested machine and environments; it does not guarantee
identical timing or bit-for-bit output on every computer.


