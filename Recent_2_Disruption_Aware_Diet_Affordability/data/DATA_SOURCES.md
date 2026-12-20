# Data sources

All files are unchanged copies of the files used by the submitted Recent 2 code (`code/Recent_2_Disruption_Aware_Diet_Affordability/`).
The notebook checks the SHA-256 of the two main files after loading (CSV line endings are ignored; `.gitattributes` keeps `data/` byte-exact).

| File | Content | Original source | Path in the submitted code |
|---|---|---|---|
| `food_prices.xlsx` | Department of Census and Statistics (DCS), Sri Lanka: monthly average retail prices, 2013-01 … 2025-09, 146 items, sheet `Sheet1`. SHA-256 `462241bc…1836` | *food-price-forecasting* repository (MIT licence badge), `data/food_prices.xlsx`, main-branch ZIP, December 2026 | `external/food-price-forecasting-main/data/` |
| `macroeconomic_and_energy_indicators.csv` | Monthly USD/LKR exchange rate and Brent crude price (used for the CotD in USD) | same repository, `exported_data/` | `external/food-price-forecasting-main/exported_data/` |
| `food.csv`, `food_nutrient.csv` | USDA FoodData Central SR Legacy rows for the 32 USDA foods mapped to the 33 basket foods (all columns kept) | *Least-Cost-Diet-Optimiser* repository (full `food_nutrient.csv` is 37 MB; only the needed `fdc_id` rows are kept, see the submitted `SUBSET_NOTE.txt`) | `external/Least-Cost-Diet-Optimiser-main/` |
| `basket_nutrients_per_kg.csv` | Nutrients per kg for the 33 foods, built from the USDA rows by `diet.py`. SHA-256 `14c9acc6…6754` | built by the submitted code | `data/nutrients_per_kg.csv` (same content; also the group's `data/basket_nutrients_per_kg.csv`) |

`reference_outputs/` is an unchanged copy of the submitted `outputs/` folder (CSV, logs, figures). The notebook's last section compares its own results with it.

## Not included

* Koenen et al.'s (2024) Ebonyi, Nigeria household data and de Moor et al.'s (2024) Syria data: not in the course materials, so the methods are applied to the Sri Lankan data above.
* The *robust-and-adaptive-supply-chain-optimization* repository: restricted licence, read as a reference only, not copied.
