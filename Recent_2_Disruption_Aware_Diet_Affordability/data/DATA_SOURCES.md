# Data sources

Both files are used unchanged. The notebook checks their SHA-256 checksums after loading (CSV with LF line endings; `.gitattributes` keeps `data/` byte-exact).

| File | SHA-256 | Original source | How it reached this folder |
|---|---|---|---|
| `food_prices.xlsx` | `462241bc9ebe7f631e7cb554726a7741fe5edeb1203f07bc558247feac361836` | Department of Census and Statistics (DCS), Sri Lanka: monthly average retail prices of CCPI items, 2013-01 to 2025-09 (153 months × 146 items, sheet `Sheet1`) | `data/food_prices.xlsx` of the *food-price-forecasting* GitHub repository (MIT licence badge in its README), main-branch ZIP downloaded December 2026. Byte-identical to the copy in the group's `Historic_2_Uncertainty_and_Multi_Objective/external/food-price-forecasting-main/data/` |
| `basket_nutrients_per_kg.csv` | `14c9acc62b0abc872c356b523118421423c10d6c0fd6460d4b9ae8155f366754` | USDA FoodData Central SR Legacy: nutrients per 100 g × 10 = per kg, for the 33 basket foods and 17 nutrients | Built by the group's `basket.py` from the *Least-Cost-Diet-Optimiser* USDA tables (`food.csv`, `food_nutrient.csv`). Byte-identical to `data/basket_nutrients_per_kg.csv` on `main` and to the Recent 1 copy |

## Basket items and conversions

Columns of `food_prices.xlsx` used for the 33 foods, units and portion caps are listed in the notebook, §1 (`BASKET`).
Conversions: eggs are priced per egg (50 g). Milk powder is priced per 400 g pack, except calendar-year 2024, where the series is per 1 kg pack (≈2.4× jump and back in 2025-01). Coconut oil is priced per litre (0.92 kg).

## Not included

* The WFP Ebonyi (Nigeria) data used by Koenen et al. (2024) and the WFP Syria data used by de Moor et al. (2024) are not public. Their methods are reproduced on the Sri Lankan data above.
* The *robust-and-adaptive-supply-chain-optimization* repository is under a restricted licence and is not used or copied.
