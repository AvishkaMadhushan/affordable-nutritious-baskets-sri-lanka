# Recent development 1 (Development 1): ML price forecasting and decision-focused optimisation

This folder reproduces Development 1 of *Report_on_Two_Recent_Developments.pdf*. The development has two parts:

1. **Forecasting volatile food prices with machine learning.** This follows Zhang et al. (2024), which compares LSTM with other ML models, and Ranaweera, Rathnayake & Ananda (2023), which finds that tree models work best for Sri Lankan vegetable prices.
2. **Judging forecasts by the decisions they lead to.** This covers predict-then-optimise (PtO) and decision-focused learning (DFL), scored by decision regret (report Eq. 1; Mandi et al. 2024).

All the numbers below come from the code in `src/` running on the provided data. No result was typed in by hand.

## Folder layout

| Folder | Contents |
|---|---|
| `src/` | the Python scripts (run them from inside `src/`) |
| `data/` | data prepared for this implementation (cached nutrient matrix) |
| `external/` | unchanged copies of the files used from the public source repositories: the `food-price-forecasting-main` code and data (src/, runners/, data/, exported_data/), the HARTI weekly vegetable dataset from `SL-Vegetable-Price-Forecaster-Org-main`, the `Knapsack` folder of `predopt-benchmarks-main` (Mandi et al. code and data) and the USDA SR Legacy rows for the basket foods |
| `outputs/` | the results reported in the final report: CSV tables, logs, `summary.txt` files and figures |
| `requirements.txt` | Python packages |
| `setup.ps1` / `run_all.ps1` | create the virtual environment / run every script in order |

Everything this implementation needs is inside this folder. It does not read any other folder.

## 1. What is reproduced, and from what

| Exp. | Script | Paper / method | Data | Code reused (copied unchanged into `external/`, imported from there) |
|---|---|---|---|---|
| E1 | `e1_monthly_forecasting.py` | Zhang et al. 2024 (LSTM vs ML), Ranaweera 2023 | Sri Lankan DCS monthly retail prices, 2013-01..2025-09, for the 33 basket foods | `food-price-forecasting-main`: FeatureEngineer, LSTMRegressor, the train_* runners for LR/RF/XGBoost/LightGBM/CatBoost, and its ARIMA order |
| E2 | `e2_ranaweera_vegetables.py` | Ranaweera et al. 2023: 4 crops, weather + diesel inputs, LR/SMOreg/MLP/RF/M5P, MAE/RMSE/RAE/RRSE | HARTI weekly retail prices, 2013–2019 (`SL-Vegetable-Price-Forecaster-Org-main`) | the repo's combined dataset and its lag design |
| E3 | `e3_dfl_basket.py` | Mandi et al. 2024: PtO vs DFL (SPO+, DBB, Fenchel–Young, DPO, NCE, MAP), relative regret | the Sri Lankan least-cost nutritious basket LP (`basket.py`) with real monthly prices | `predopt-benchmarks-main/Knapsack`: SPOlayer, DBBlayer, FenchelYoungLoss, perturbed, NCE/MAP, batch_solve, growpool_fn |
| E4 | `e4_predopt_knapsack.py` | Mandi et al. 2024 Knapsack benchmark, capacity 60 | the repo's own `Trainer/Data.npz` | the repo's own PO_models, data module and config.json, with the same loop as `testknapsack.py` |
| E5 | `e5_analysis.py` | report Eq. 1: E1 forecasts fed through the basket LP, then regret | outputs of E1 and E3 | – |

`basket.py` is the downstream decision problem: a Stigler-type least-cost diet LP. It has 33 Sri Lankan foods, USDA SR Legacy nutrient values (taken from `Least-Cost-Diet-Optimiser-main`), 17 nutrient requirements and portion caps, and is solved with HiGHS.

## 2. How to run

From this folder, in PowerShell:

```powershell
.\setup.ps1      # once: creates .venv and installs requirements.txt
.\run_all.ps1    # runs every script in order and rewrites outputs/
```

Or run the scripts one by one:

```powershell
cd src
..\.venv\Scripts\python basket.py
..\.venv\Scripts\python e1_monthly_forecasting.py
..\.venv\Scripts\python e2_ranaweera_vegetables.py
..\.venv\Scripts\python e3_dfl_basket.py
```

E4 needs its own environment, `.venv_knapsack`, because the Knapsack code needs numpy below 2. `setup.ps1` creates both environments, and `run_all.ps1` runs E4 with `.venv_knapsack`. To run E4 by hand:

```powershell
cd src
..\.venv_knapsack\Scripts\python e4_predopt_knapsack.py
..\.venv\Scripts\python e5_analysis.py
```

**Hardware used:** Intel i9-9900K (16 threads), NVIDIA GTX 1660 Ti (6 GB), Windows 11, Python 3.12.

- **E1** runs 8 foods in parallel. The repo's LSTM chooses CUDA on its own.
- **E3 and E4** run their training jobs in parallel: 14 and 14 processes. On a smaller PC set `$env:CM_JOBS` (E1, E3) and `$env:KNAP_JOBS` (E4) to a lower number first.
- **E4 completeness check:** if any of the 100 runs fails (for example, a full disk), `e4_predopt_knapsack.py` exits with an error and does not replace the saved results; the partial table goes to `outputs/knapsack/knapsack_cap60_results_INCOMPLETE.csv`.
- Their DFL layers are pinned to the CPU because every gradient step calls an LP or MIP solver, which runs on the CPU.

Run times on this machine: E1 4.6 min, E2 22 min, E3 12 min, E4 67 min. `e5_analysis.py` also writes `outputs/RESULTS.md`, which collects every table in one place.

## 3. Results

### 3.1 E1: monthly price forecasting (test 2023-01..2025-09, one step ahead, 33 foods)

Source: `outputs/forecasting/summary_by_model.csv`

| Model | Mean MAPE % | Median MAPE % | Median R² | Foods where best |
|---|---|---|---|---|
| ARIMA(1,1,1) | **8.50** | 6.00 | 0.62 | 18 |
| Naive (last value) | 8.72 | 5.18 | 0.61 | 9 |
| XGBoost | 13.49 | 11.15 | −0.13 | 1 |
| Random forest | 15.56 | 15.44 | −0.15 | 2 |
| CatBoost | 17.79 | 16.74 | −0.85 | 2 |
| LSTM (repo, multivariate) | 18.37 | 16.42 | −0.51 | 0 |
| LightGBM | 21.05 | 20.08 | −1.44 | 0 |
| LSTM (univariate, Zhang-style) | 21.66 | 20.34 | −0.36 | 1 |
| Linear regression | 25.02 | 23.54 | −1.26 | 0 |

**Finding:** in this period, Zhang et al.'s claim (LSTM beats classical models) is not reproduced on Sri Lankan monthly data. The best models are simple ones that follow the latest value. The training data ends in 2022 (a 108% inflation year). The test period (2023–25) is one of falling, then stable, prices, so models that learned crisis-era dynamics extrapolate badly. Section 3.4 of the report flags exactly this weakness ("weak under new market regimes").

**Leakage in the repo's features** (`outputs/forecasting/leakage_comparison.csv`, median over foods). In `food-price-forecasting-main`, the rolling, EWMA and pct_change features for month t are computed from y_t itself. With the repo's features unchanged, linear regression scores MAPE 0.24% and R² 0.999. After shifting the features so that only information up to month t−1 is used, it scores MAPE 23.5%. All results above use the shifted (honest) features.

### 3.2 E2: replication of Ranaweera et al. (2023)

Source: `outputs/vegetables/best_model_per_crop.csv` and `summary_mean_over_crops.csv`

- **Paper set-up** (same-week rainfall, temperature and diesel price; 10-fold CV): **Random forest is the best model for all four crops** (beans, carrot, brinjal, pumpkin), as in the paper. Its RRSE is 86–92%, however, so it is only a little better than predicting the mean.
- **Time-ordered hold-out** (train 2013–17, test 2018–19): every model with the paper's inputs does worse than the training mean (mean RRSE over crops 102–142%). Under a time split, the paper's inputs alone do not forecast prices.
- **With price lags added** (feature set B): linear regression is best for all four crops. Its RRSE is 29–46%, and it scores 33.8% on the hold-out, averaged over crops.

### 3.3 E3: PtO vs DFL on the Sri Lankan basket (test 2023-01..2025-09, 3 seeds)

Source: `outputs/dfl/regret_comparison_test.csv`. Relative regret = regret / optimal cost; absolute regret is in LKR per adult per day.

| Method | Family | Rel. regret % | Abs. regret LKR/day | MAPE % |
|---|---|---|---|---|
| ARIMA(1,1,1) → LP | PtO (E1 forecaster) | **0.57** | 2.72 | 8.50 |
| Linear (MSE) → LP | PtO, two-stage | 0.77 ± 0.13 | 3.62 | 8.61 |
| SPO+ | DFL | 0.83 ± 0.02 | 3.88 | 9.91 |
| DBB, FY, NCE, MAP | DFL | 0.84 | 3.88 | 8.57 |
| Naive (last month) | – | 0.84 | 3.88 | 8.57 |
| DPO | DFL | 0.90 ± 0.10 | 4.16 | 9.92 |
| XGBoost → LP | PtO (E1) | 2.10 | 9.93 | 13.49 |
| Random forest → LP | PtO (E1) | 3.07 | 14.50 | 15.56 |
| LSTM univariate → LP | PtO (E1) | 3.89 | 18.38 | 21.66 |
| CatBoost → LP | PtO (E1) | 4.20 | 19.76 | 17.79 |
| LightGBM → LP | PtO (E1) | 5.35 | 25.31 | 21.05 |
| LSTM repo → LP | PtO (E1) | 6.83 | 32.58 | 18.37 |
| Linear regression → LP | PtO (E1) | 21.09 | 100.62 | 25.02 |

**Findings**

- **Regret and MAPE rank models differently.** The repo LSTM has lower MAPE than the univariate LSTM (18.4% vs 21.7%) but almost twice the regret (6.8% vs 3.9%). This is the central point of Mandi et al.
- **DFL does not beat PtO here.** For DBB, FY, NCE and MAP, validation regret (2022) never fell below the untrained model's, so selection kept the naive forecast. FY and MAP became unstable (validation regret up to 78%; `outputs/dfl/dfl_learning_curves.csv`). DBB's gradient was zero at the tested λ values.
- This agrees with Mandi et al.'s overall conclusion: no DFL method dominates, and the gains are problem-dependent. With 95 training months and a regime change, DFL gives no benefit for the basket problem.

### 3.4 E4: Mandi et al. Knapsack benchmark (capacity 60, 10 seeds)

Source: `outputs/knapsack/knapsack_cap60_summary.csv`. The benchmark ran 100 times (10 configs × 10 seeds, 35 epochs each) and every run finished. The repo's own data and its tuned hyper-parameters (`config.json`) were used. Total time was 67 minutes, running 14 jobs at once.

| Method (repo config) | Name in the paper | Test relative regret, mean ± sd (10 seeds) |
|---|---|---|
| IMLE | I-MLE | **10.8% ± 0.5** |
| DBB | DBB | 11.0% ± 0.6 |
| IntOpt | HSD | 11.5% ± 0.8 |
| SPO | SPO+ | 14.3% ± 3.1 |
| baseline_mse | PF (prediction-focused) | 14.9% ± 2.5 |
| CachingPO_MAP_c | MAP | 16.4% ± 1.4 |
| CachingPO_pairwise_diff | Pairwise(diff), LTR | 16.7% ± 3.0 |
| CachingPO_listwise | Listwise, LTR | 27.8% ± 6.3 |
| FenchelYoung | FY | 28.8% ± 3.5 |
| CachingPO_pairwise | Pairwise, LTR | 30.2% ± 7.0 |
| DCOL | QPTL | not run (see section 6) |

**Comparison with Mandi et al. (2024), section 5 and Figure 9 (capacity 60).** The paper reports that QPTL is best, that DBB, I-MLE, HSD, SPO and MAP have lower regret than PF, and that FY and the learning-to-rank losses do poorly.

- **Reproduced:** I-MLE, DBB, HSD and SPO+ beat PF, and FY and two of the three learning-to-rank losses are much worse.
- **Not reproduced:** MAP is slightly worse than PF here (16.4% vs 14.9%), not better.
- **Not tested:** QPTL, because DCOL could not be run.
- **Accuracy vs decisions:** PF has the lowest prediction MSE (95.6k) but only mid-ranked regret. This repeats E3's point that the most accurate model is not the one that leads to the best decisions.
- **Exact values:** the paper gives results only as box plots, so the comparison is about ranking, not exact values.

### 3.5 Figures (`outputs/figures/`)

| Figure | Shows |
|---|---|
| fig1 | optimal basket cost per month |
| fig2–fig3 | E1 MAPE by model, and by food × model heat map |
| fig4 | example forecasts |
| fig5 | leakage comparison |
| fig6 | E2 RRSE |
| fig7–fig9 | regret comparison, MAPE vs regret, regret per month |
| fig10 | DFL learning curves |
| fig11 | E4 Knapsack regret box plots |

## 4. Changes made on top of the source code (all documented in the script headers)

1. **E1 target leakage:** the repo's feature row is shifted by one month. The leaky variant is also run, to measure the leak.
2. **E1 LSTM test windows:** prediction is done on [train; test], so test windows have real history and are not zero-padded.
3. **E1 ARIMA:** the repo's (1,1,1) order is kept, but forecasts are one step ahead, filtered on actual past values, so they are comparable with the other models.
4. **E3:** the predopt layers are used with `minimize=True` on the basket LP. The FY and DPO layers get `device=cpu`, because the repo picks CUDA automatically, which clashed with the CPU solver.
5. **E4:** this replaces `testknapsack.py`, which imports `distutils` and was removed in Python 3.12. The same loop and hyper-parameters are used, with these differences:
   - `num_workers=0`;
   - runs execute in parallel;
   - Lightning 2.x instead of 1.6;
   - the checkpoint behaviour matches the repo: there is no monitor, so the last epoch's model is used.
6. **E2:** XGBoost and LightGBM are pinned to one thread (n_jobs=1). With their default threading, a fit on 360 rows took 99 s instead of 1.8 s. Results are unaffected.

## 5. Assumptions

- **Food-to-USDA mapping:** each of the 33 Sri Lankan foods is mapped to the closest USDA SR Legacy entry (`basket.py`, `data/basket_nutrients_per_kg.csv`). Sri Lankan food composition tables were not available.
- **Unit conversions:**
  - eggs are priced per egg, at 50 g each;
  - milk powder is priced per 400 g pack, except in 2024, when the series is per 1 kg;
  - coconut oil is taken as 1 L = 0.92 kg.
- **Requirements** are for one reference adult. The micronutrient values come from `constraints.csv`. The energy range is 2030–2500 kcal; 2030 kcal is the DCS poverty-line norm. Protein is ≥ 50 g, fat 34–97 g and fibre ≥ 25 g.
- **Train/validation/test split:** train ≤ 2021 (E3; E1 trains to 2022-12), validation 2022, test 2023-01..2025-09.
- **E2 differences from the paper's data:** weekly HARTI data for 2013–2019 is used instead of the paper's daily data for 2018–2021. There is no production series, and Colombo stands in for Narahenpita. M5P is replaced by LightGBM with linear leaves.

## 6. Limitations and errors

- **Zhang et al. (2024):** the PDF and its Beijing data are not in the folder. The method is applied to Sri Lankan data, so their numbers cannot be compared directly.
- **Ranaweera et al.'s dataset** is not public. E2 is therefore a method replication, not a numeric one.
- **E3 tuning** uses a small grid (2–4 configurations per method) and a linear predictor shared across foods, as in Mandi et al.'s Knapsack and Energy set-ups. A larger model or grid might change the DFL results.
- **E4:** DCOL could not be run. It needs `cvxpylayers` → `diffcp`, which has no Windows wheel for Python 3.12 and needs a C++ compiler. Library versions are newer than the repo's pins (torch 2.5 vs 1.12, Lightning 2.6 vs 1.6), so small numeric differences from the paper are expected.
- **GPU:** results from the GPU-trained LSTM can differ slightly from a CPU run because of floating-point non-determinism.
- **Earlier crash:** the first attempt on the original PC (3.8 GB RAM) ran out of memory during E1. Every result here comes from the clean re-run on the machine described above.
