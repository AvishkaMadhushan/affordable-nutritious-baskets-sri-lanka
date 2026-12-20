# Recent Development 2 — Disruption-Aware Healthy Diet Affordability

Implementation of **Recent Development 2** for the CM4604 group project *Affordable nutritious food baskets for Sri Lanka*.
Everything is in one Google Colab notebook:
[`Recent2_Disruption_Aware_Diet_Affordability.ipynb`](Recent2_Disruption_Aware_Diet_Affordability.ipynb).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AvishkaMadhushan/affordable-nutritious-baskets-sri-lanka/blob/induwara/Recent_2_Disruption_Aware_Diet_Affordability/Recent2_Disruption_Aware_Diet_Affordability.ipynb)

## Data on Google Drive

The notebook reads its data from Google Drive. Create this folder and upload the files:

```
MyDrive/
└── CM4604_Recent2/
    ├── data/
    │   ├── food_prices.xlsx              <- upload (monthly DCS retail prices, 2013-01 .. 2025-09)
    │   └── basket_nutrients_per_kg.csv   <- optional: downloaded from this repo's data/ if missing
    └── outputs/                          <- created by the notebook (tables + figures)
```

`food_prices.xlsx` is `data/food_prices.xlsx` from the *food-price-forecasting* repository (unchanged).

## Run

1. Open the notebook in Colab (badge above).
2. *Runtime → Run all* and allow Colab to mount Google Drive.
