# Development 1 - results (auto-generated from outputs/*.csv)

## Least-cost basket (perfect information)

Mean cost per adult per day, LKR:

|      |   LKR/day |
|-----:|----------:|
| 2013 |     146.2 |
| 2014 |     156   |
| 2015 |     159.5 |
| 2016 |     151.6 |
| 2017 |     163.6 |
| 2018 |     167.3 |
| 2019 |     190.2 |
| 2020 |     196.7 |
| 2021 |     242.4 |
| 2022 |     428.1 |
| 2023 |     476.8 |
| 2024 |     477   |
| 2025 |     475.8 |


## E1 - monthly price forecasting, test 2023-01..2025-09 (33 foods, one-step-ahead)

| model                          |   MAPE_mean |   MAPE_median |   RMSE_mean |   MAE_mean |   R2_median |   n_foods_best_MAPE |
|:-------------------------------|------------:|--------------:|------------:|-----------:|------------:|--------------------:|
| ARIMA(1,1,1)                   |        8.5  |          6    |       53.34 |      37.32 |        0.62 |                  18 |
| Naive (last value)             |        8.72 |          5.18 |       54.75 |      37.86 |        0.61 |                   9 |
| XGBoost                        |       13.49 |         11.15 |       91.91 |      69.25 |       -0.13 |                   1 |
| RandomForest                   |       15.56 |         15.44 |      101.94 |      76.88 |       -0.15 |                   2 |
| CatBoost                       |       17.78 |         16.74 |      122.76 |      97.93 |       -0.85 |                   2 |
| LSTM (repo, multivariate)      |       18.37 |         16.42 |      113.17 |      88.04 |       -0.51 |                   0 |
| LightGBM                       |       21.05 |         20.08 |      146.52 |     122.77 |       -1.44 |                   0 |
| LSTM (univariate, Zhang-style) |       21.66 |         20.34 |      123.08 |     105.36 |       -0.36 |                   1 |
| LinearRegression               |       25.02 |         23.54 |      167.96 |     143.73 |       -1.25 |                   0 |


### Target leakage in the original repo features (median over 33 foods)

| model            |   MAPE_repo_features_leaky |   MAPE_shifted_no_leak |   R2_repo_features_leaky |   R2_shifted_no_leak |
|:-----------------|---------------------------:|-----------------------:|-------------------------:|---------------------:|
| LightGBM         |                     21.303 |                 20.079 |                   -1.498 |               -1.438 |
| LinearRegression |                      0.242 |                 23.539 |                    0.999 |               -1.255 |
| XGBoost          |                     10.01  |                 11.146 |                    0.169 |               -0.131 |


## E2 - Ranaweera et al. (2023) replication on HARTI weekly prices

Best model (lowest RRSE) per crop / feature set / protocol:

| crop               | features         | protocol                           | model                |   RRSE_% |   MAE |   MAPE |
|:-------------------|:-----------------|:-----------------------------------|:---------------------|---------:|------:|-------:|
| Beans              | A_paper_faithful | CV10                               | Random Forest        |    86.38 | 37.53 |  22.32 |
| Beans              | A_paper_faithful | TIME (train 2013-17, test 2018-19) | SMOreg (SVR-RBF)     |    98.02 | 60.26 |  31.05 |
| Beans              | B_forecasting    | CV10                               | Linear Regression    |    46.05 | 19.18 |  11.13 |
| Beans              | B_forecasting    | TIME (train 2013-17, test 2018-19) | Linear Regression    |    44.81 | 25.72 |  12.74 |
| Carrot             | A_paper_faithful | CV10                               | Random Forest        |    86.05 | 44.99 |  26.48 |
| Carrot             | A_paper_faithful | TIME (train 2013-17, test 2018-19) | XGBoost (repo-style) |    97.25 | 63.61 |  29.81 |
| Carrot             | B_forecasting    | CV10                               | Linear Regression    |    29.82 | 14.21 |   7.84 |
| Carrot             | B_forecasting    | TIME (train 2013-17, test 2018-19) | Linear Regression    |    29.81 | 17.1  |   7.84 |
| Eggplant (brinjal) | A_paper_faithful | CV10                               | Random Forest        |    89.07 | 26.76 |  26.53 |
| Eggplant (brinjal) | A_paper_faithful | TIME (train 2013-17, test 2018-19) | SMOreg (SVR-RBF)     |    87.58 | 30.23 |  20.55 |
| Eggplant (brinjal) | B_forecasting    | CV10                               | Linear Regression    |    34.84 | 10.2  |   9.71 |
| Eggplant (brinjal) | B_forecasting    | TIME (train 2013-17, test 2018-19) | Linear Regression    |    31.44 | 11.88 |   9.2  |
| Pumpkin            | A_paper_faithful | CV10                               | Random Forest        |    91.88 | 17.03 |  19.07 |
| Pumpkin            | A_paper_faithful | TIME (train 2013-17, test 2018-19) | XGBoost (repo-style) |   109.65 | 21.04 |  21.97 |
| Pumpkin            | B_forecasting    | CV10                               | Linear Regression    |    28.79 |  5.14 |   5.74 |
| Pumpkin            | B_forecasting    | TIME (train 2013-17, test 2018-19) | Linear Regression    |    28.92 |  5.41 |   5.64 |


RRSE % (lower is better; 100 % = predicting the training mean):

|                                                                                     |   Beans |   Carrot |   Eggplant (brinjal) |   Pumpkin |
|:------------------------------------------------------------------------------------|--------:|---------:|---------------------:|----------:|
| ('A_paper_faithful', 'CV10', 'Linear Regression')                                   |    93.9 |     97.5 |                 96.1 |      93.4 |
| ('A_paper_faithful', 'CV10', 'M5P-like model tree')                                 |    90.1 |     92.7 |                 92.5 |      95.2 |
| ('A_paper_faithful', 'CV10', 'Multilayer Perceptron')                               |    99.7 |     98.9 |                 97.7 |     101.3 |
| ('A_paper_faithful', 'CV10', 'Random Forest')                                       |    86.4 |     86   |                 89.1 |      91.9 |
| ('A_paper_faithful', 'CV10', 'SMOreg (SVR-RBF)')                                    |    87.5 |     90.7 |                 89.4 |      92.6 |
| ('A_paper_faithful', 'CV10', 'XGBoost (repo-style)')                                |    89.3 |     90.6 |                 92.9 |      96.3 |
| ('A_paper_faithful', 'TIME (train 2013-17, test 2018-19)', 'Linear Regression')     |   100.9 |    105.9 |                101   |     110.6 |
| ('A_paper_faithful', 'TIME (train 2013-17, test 2018-19)', 'M5P-like model tree')   |   110.9 |     98.3 |                108.8 |     248.5 |
| ('A_paper_faithful', 'TIME (train 2013-17, test 2018-19)', 'Multilayer Perceptron') |   123.1 |    119.1 |                116.4 |     133.9 |
| ('A_paper_faithful', 'TIME (train 2013-17, test 2018-19)', 'Random Forest')         |   103.4 |     97.4 |                 98.9 |     115.6 |
| ('A_paper_faithful', 'TIME (train 2013-17, test 2018-19)', 'SMOreg (SVR-RBF)')      |    98   |    102.2 |                 87.6 |     123.1 |
| ('A_paper_faithful', 'TIME (train 2013-17, test 2018-19)', 'XGBoost (repo-style)')  |   101.5 |     97.2 |                101.4 |     109.7 |
| ('B_forecasting', 'CV10', 'Linear Regression')                                      |    46   |     29.8 |                 34.8 |      28.8 |
| ('B_forecasting', 'CV10', 'M5P-like model tree')                                    |    49.6 |     32.6 |                 35   |      30.7 |
| ('B_forecasting', 'CV10', 'Multilayer Perceptron')                                  |    68.4 |     47.2 |                 46.5 |      45.5 |
| ('B_forecasting', 'CV10', 'Random Forest')                                          |    49.7 |     33.2 |                 38.1 |      29.1 |
| ('B_forecasting', 'CV10', 'SMOreg (SVR-RBF)')                                       |    54.1 |     36.4 |                 45.7 |      30.3 |
| ('B_forecasting', 'CV10', 'XGBoost (repo-style)')                                   |    52   |     32.6 |                 38   |      30.4 |
| ('B_forecasting', 'TIME (train 2013-17, test 2018-19)', 'Linear Regression')        |    44.8 |     29.8 |                 31.4 |      28.9 |
| ('B_forecasting', 'TIME (train 2013-17, test 2018-19)', 'M5P-like model tree')      |    47.4 |     30.5 |                 35   |      32.2 |
| ('B_forecasting', 'TIME (train 2013-17, test 2018-19)', 'Multilayer Perceptron')    |    80.8 |     60.7 |                 83.8 |      83.9 |
| ('B_forecasting', 'TIME (train 2013-17, test 2018-19)', 'Random Forest')            |    54.4 |     33.4 |                 43.6 |      30.1 |
| ('B_forecasting', 'TIME (train 2013-17, test 2018-19)', 'SMOreg (SVR-RBF)')         |    62.4 |     47.5 |                 49.7 |      40   |
| ('B_forecasting', 'TIME (train 2013-17, test 2018-19)', 'XGBoost (repo-style)')     |    47.3 |     37.5 |                 40.5 |      33   |


## E3 - Decision quality on the basket LP, test 2023-01..2025-09

Relative regret = (cost of basket chosen with forecasts - optimal cost) / optimal cost, at true prices. DFL rows: mean (sd) over 3 seeds.

| method                              | family                                |   rel_regret_mean |   rel_regret_sd |   abs_regret_LKR_day |   MAPE_mean |
|:------------------------------------|:--------------------------------------|------------------:|----------------:|---------------------:|------------:|
| PtO: ARIMA(1,1,1)                   | Predict-then-optimise (E1 forecaster) |             0.569 |           0     |                2.719 |       8.503 |
| PtO: Linear (MSE)                   | Predict-then-optimise (linear, MSE)   |             0.77  |           0.132 |                3.618 |       8.613 |
| SPO+                                | Decision-focused learning (linear)    |             0.833 |           0.02  |                3.878 |       9.91  |
| DBB                                 | Decision-focused learning (linear)    |             0.836 |           0     |                3.878 |       8.572 |
| NCE                                 | Decision-focused learning (linear)    |             0.836 |           0     |                3.878 |       8.572 |
| MAP                                 | Decision-focused learning (linear)    |             0.836 |           0     |                3.878 |       8.572 |
| Naive (last month, theta=0)         | Naive                                 |             0.836 |         nan     |                3.878 |       8.572 |
| FY                                  | Decision-focused learning (linear)    |             0.836 |           0     |                3.878 |       8.572 |
| PtO: Naive (last value)             | Predict-then-optimise (E1 forecaster) |             0.836 |           0     |                3.878 |       8.724 |
| DPO                                 | Decision-focused learning (linear)    |             0.895 |           0.101 |                4.158 |       9.921 |
| PtO: XGBoost                        | Predict-then-optimise (E1 forecaster) |             2.1   |           0     |                9.932 |      13.488 |
| PtO: RandomForest                   | Predict-then-optimise (E1 forecaster) |             3.073 |           0     |               14.495 |      15.56  |
| PtO: LSTM (univariate, Zhang-style) | Predict-then-optimise (E1 forecaster) |             3.89  |           0     |               18.38  |      21.656 |
| PtO: CatBoost                       | Predict-then-optimise (E1 forecaster) |             4.195 |           0     |               19.758 |      17.785 |
| PtO: LightGBM                       | Predict-then-optimise (E1 forecaster) |             5.354 |           0     |               25.312 |      21.053 |
| PtO: LSTM (repo, multivariate)      | Predict-then-optimise (E1 forecaster) |             6.825 |           0     |               32.584 |      18.37  |
| PtO: LinearRegression               | Predict-then-optimise (E1 forecaster) |            21.089 |           0     |              100.615 |      25.019 |


Validation year 2022 (crisis, used for model selection):

| method                      |   rel_regret_mean |   rel_regret_sd |   MAPE_mean |
|:----------------------------|------------------:|----------------:|------------:|
| DBB                         |             0.688 |           0     |       9.675 |
| DPO                         |             0.657 |           0.053 |      11.395 |
| FY                          |             0.688 |           0     |       9.675 |
| MAP                         |             0.688 |           0     |       9.675 |
| MSE                         |             0.62  |           0.014 |      11.424 |
| NCE                         |             0.688 |           0     |       9.675 |
| Naive (last month, theta=0) |             0.688 |         nan     |       9.675 |
| SPO+                        |             0.677 |           0.01  |      13.518 |


## E4 - Official predopt-benchmarks Knapsack (capacity 60) re-run

| config                  |   test_rel_regret_mean |   test_rel_regret_sd |   test_mse_mean |   n_seeds |   train_seconds_mean |
|:------------------------|-----------------------:|---------------------:|----------------:|----------:|---------------------:|
| IMLE                    |                 0.1082 |               0.0049 |        143852   |        10 |              899.786 |
| DBB                     |                 0.1098 |               0.006  |        143663   |        10 |              876.853 |
| IntOpt                  |                 0.1145 |               0.0079 |        142592   |        10 |              760.388 |
| SPO                     |                 0.1425 |               0.0314 |        109643   |        10 |              789.827 |
| baseline_mse            |                 0.149  |               0.0246 |         95566.9 |        10 |              133.859 |
| CachingPO_MAP_c         |                 0.1639 |               0.014  |        117649   |        10 |              214.124 |
| CachingPO_pairwise_diff |                 0.167  |               0.0295 |        107602   |        10 |              552.9   |
| CachingPO_listwise      |                 0.2779 |               0.0632 |        147056   |        10 |              214.719 |
| FenchelYoung            |                 0.2884 |               0.0351 |        147060   |        10 |              491.947 |
| CachingPO_pairwise      |                 0.3022 |               0.0699 |        146726   |        10 |              391.51  |

