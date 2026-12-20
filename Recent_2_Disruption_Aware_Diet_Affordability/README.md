# Recent Development 2 — Disruption-Aware Healthy Diet Affordability

Implementation of **Recent Development 2** for the CM4604 group project *Affordable nutritious food baskets for Sri Lanka*
(report sections on Development 2: Koenen et al. 2024; de Moor et al. 2024). Everything is in one notebook that runs in Google Colab:
[`Recent2_Disruption_Aware_Diet_Affordability.ipynb`](Recent2_Disruption_Aware_Diet_Affordability.ipynb).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AvishkaMadhushan/affordable-nutritious-baskets-sri-lanka/blob/induwara/Recent_2_Disruption_Aware_Diet_Affordability/Recent2_Disruption_Aware_Diet_Affordability.ipynb)

## Run

**Colab (no Google Drive, no uploads).** Click the badge, then *Runtime → Run all*. The notebook downloads the two data files from
[`data/`](data/) in this repository, checks their SHA-256 checksums and writes all tables and figures to `outputs/`
(zipped as `recent2_outputs.zip` at the end). While the repository is private, GitHub refuses anonymous downloads:
the notebook then shows an upload dialog — select `food_prices.xlsx` and then `basket_nutrients_per_kg.csv` from this `data/` folder
(download them from GitHub first). Opening a private repository in Colab also needs *File → Open notebook → GitHub → Include private repos*. Run time in Colab: about 10–15 minutes (D2 depth-5 tree and D4 SOCPs are the longest parts).

**Locally.** Python 3.10+ with `numpy pandas scipy matplotlib openpyxl cvxpy`, then run the notebook from inside this folder;
the files in `data/` are used directly.

If the branch is merged or renamed, change `GITHUB_BRANCH` in the first code cell.

## What is reproduced

| Part | Method | Source | Notebook |
|---|---|---|---|
| Basket model | Least-cost nutritious basket LP: 33 foods, 17 nutrient bounds for one adult, portion caps (the group's shared model) | Stigler/Dantzig diet LP | §1 |
| **D1** | Monthly cost of a nutritious adequate basket (CoNA) 2013-01 … 2025-09, value of substitution, dual-based nutrient cost drivers, food-group cost shares | Wallingford et al. (2024); FAO SOFI (2025) | §2 |
| **D2** | **Reproduction of the binary search tree (BST)**: branching on foods in each node's basket, duplicate/infeasible pruning, subset cost increase (5 % threshold), marginal cost increase over all partitions, substitute effects; depth 5 | Koenen et al. (2024), *Frontiers in Nutrition* 11:1425749 | §3 |
| **D3** | Disruption tests: food-group price shocks with/without substitution, named import/vegetable/fuel/unavailability scenarios, replay of a Sep-2021 basket through the 2022 crisis | Development 2 disruption testing | §4 |
| **D4** | **Reproduction of the ellipsoidal robust model** $\min_x \mu^\top x + \Omega\lVert\Sigma^{1/2}x\rVert_2$ (SOCP), NO vs RO on nominal / worst-case / average of 500 uniform scenarios, and folding horizon vs fixed commitments | de Moor et al. (2024), *EJOR* 318(1):269–285 | §5 |

## Data

See [`data/DATA_SOURCES.md`](data/DATA_SOURCES.md). In short:

* `food_prices.xlsx` — DCS monthly retail prices, 2013-01 … 2025-09, from the MIT-licensed *food-price-forecasting* repository (unchanged; identical to the group's Historic 2 copy).
* `basket_nutrients_per_kg.csv` — USDA SR Legacy nutrients for the 33 foods (identical to the group's `data/` file).

The WFP data of the original papers (Ebonyi, Nigeria; Syria) are not public, so both methods are reproduced on the Sri Lankan data.

## Results

Reference run (outputs in [`outputs/`](outputs/), summary in [`outputs/findings.txt`](outputs/findings.txt)):

| Part | Result |
|---|---|
| D1 | CoNA rose from 146 LKR/adult/day (2013 mean) to 504 at the crisis peak (2023-01), +108 % on 2021; 474 in 2025-09. Keeping the 2013 basket would have cost up to 37 % more than re-optimising. Calcium is the most cost-driving requirement. |
| D2 | Milk powder is indispensable in every month tested (+121 % to +150 % if unavailable); okra (+16–17 %) and coconut oil (+6 %, 2022-09) also become indispensable after the crisis. The depth-5 tree for 2025-09 (9 508 nodes, 17 943 LPs) finds 365 indispensable exclusion sets, 324 of them infeasible, almost all showing substitute effects — as in Koenen et al., infeasibility appears only deep in the tree. |
| D3 | A +100 % price rise for animal foods raises the basket cost by 44.7 %. A basket fixed at Sep-2021 prices cost up to 10.4 % more than re-optimising during the crisis. Losing milk powder and dhal together raises the cost by 122 %. |
| D4a | The robust basket changes little: at Ω = 3 the theoretical worst case is 345 vs 347 LKR/day (2022-01) for about 1 LKR/day more at nominal prices. |
| D4b | The nominal model with a monthly folding horizon has the lowest mean regret (3.0 %). With fixed commitments the robust model lowers the worst month (e.g. 31.1 % vs 36.4 % for 6 months) but raises the mean regret (4.9 % vs 4.4 %). This agrees with de Moor et al.: robustness matters only when decisions cannot be updated, and re-planning monthly is the simplest good policy. |

## Differences from the original papers

* **Koenen et al.**: same BST rules and evaluation; the basket is one Sri Lankan adult with 33 foods and national prices instead of a WFP household of five in Ebonyi, so the indispensable foods differ.
* **de Moor et al.**: same ellipsoidal set, Ω range 0–5, NO/RO comparison and 500 uniform scenarios; the household basket replaces the WFP network (procurement, routing, transfer modality) and the adaptive robust variants (ARO, PRO-A) are not reproduced. Folding horizon vs fixed commitments is tested on real 2018–2025 prices. Mean/covariance windows (6/24 months) are our choice.
* de Moor et al.'s companion code (*robust-and-adaptive-supply-chain-optimization*) has a restricted licence and was not used or copied.

## Files

```
Recent_2_Disruption_Aware_Diet_Affordability/
  README.md
  Recent2_Disruption_Aware_Diet_Affordability.ipynb
  data/        food_prices.xlsx, basket_nutrients_per_kg.csv, DATA_SOURCES.md
  outputs/     tables (CSV), figures (PNG) and findings.txt from the reference run
```
