# Statistical findings — delivery lateness



**Scope.** Development period only (train + validation, 2016-09-15 to 2018-05-14); the test period was not examined.
All results are observational associations — they do not establish causes.

## 1. Delivery performance
* Delivered orders analysed: **74,736**; late: **5,621** →
  late rate **7.52%** (95% Wilson CI 7.33%–7.71%).
* The late rate is not stable over time: it spikes in the Nov–Dec 2017 peak and again in Feb–Mar 2018.
  A model trained on one period and tested on another must cope with this shift.

![monthly](figures/eda_monthly_late_rate.png)
![delay](figures/eda_delay_distribution.png)

### Descriptive statistics
|                        |   count |   mean |    std |     min |    25% |    50% |    75% |     95% |      max |   variance |
|:-----------------------|--------:|-------:|-------:|--------:|-------:|-------:|-------:|--------:|---------:|-----------:|
| actual_delivery_days   |   74736 |  13.54 |  10.09 |    0.53 |   7.25 |  11.17 |  16.92 |   31.41 |   209.63 |     101.74 |
| promised_delivery_days |   74736 |  25.07 |   8    |    8    |  20    |  24    |  29    |   38    |   156    |      63.99 |
| delay_days             |   74736 | -11.59 |  10.28 | -147    | -17    | -13    |  -8    |    5    |   188    |     105.78 |
| distance_km            |   74351 | 614.03 | 595.31 |    0    | 216.23 | 447.89 | 810.23 | 2104.08 |  5338.62 |  354398    |
| freight_ratio          |   74736 |   0.31 |   0.31 |    0    |   0.13 |   0.22 |   0.38 |    0.84 |    21.45 |       0.1  |
| total_price            |   74736 | 136.46 | 205.07 |    0.85 |  45.9  |  86.9  | 149.9  |  399    | 13440    |   42053    |
| approval_delay_hours   |   74736 |  10.29 |  20.77 |    0    |   0.21 |   0.33 |  14.2  |   48.63 |   741.44 |     431.53 |

## 2. Geography
* Northeast vs. other regions: 14.60% vs 6.77% late; difference 7.83 pp
  (95% CI 6.99 to 8.67 pp), risk ratio 2.16, p <0.001.

![state](figures/eda_late_rate_by_state.png)
![distance](figures/eda_distance_vs_late.png)

## 3. Categorical associations (chi-square; levels with <30 orders dropped)
| variable         |      chi2 |   dof | p_value   |   cramers_v |   min_expected |   levels |
|:-----------------|----------:|------:|:----------|------------:|---------------:|---------:|
| customer_region  |  597.086  |     4 | <0.001    |      0.0894 |       109.733  |        5 |
| customer_state   | 1945.1    |    26 | <0.001    |      0.1613 |         2.3316 |       27 |
| payment_type     |    6.4326 |     3 | 0.092     |      0.0093 |        58.0537 |        4 |
| product_category |  162.239  |    58 | <0.001    |      0.0467 |         2.484  |       59 |

Cramér's V measures effect size: values below 0.1 are weak even when p is tiny — with ~74k orders almost
any difference is "significant", so effect sizes matter more than p-values.

## 4. Late vs on-time numeric comparisons (Welch's t-test + Mann-Whitney U)
| variable               |   mean_late |   mean_on_time |   median_late |   median_on_time |   diff_of_means | diff 95% CI        | welch_p   |   cohens_d | mannwhitney_p   |   rank_biserial |
|:-----------------------|------------:|---------------:|--------------:|-----------------:|----------------:|:-------------------|:----------|-----------:|:----------------|----------------:|
| distance_km            |     811.024 |        598.024 |       567.119 |          437.599 |         213     | [194, 232]         | <0.001    |      0.359 | <0.001          |           0.201 |
| freight_ratio          |       0.325 |          0.304 |         0.232 |            0.222 |           0.021 | [0.0127, 0.0303]   | <0.001    |      0.068 | <0.001          |           0.033 |
| approval_delay_hours   |      12.27  |         10.126 |         0.383 |            0.321 |           2.144 | [1.42, 2.87]       | <0.001    |      0.103 | <0.001          |           0.081 |
| promised_delivery_days |      24.701 |         25.105 |        24     |           24     |          -0.404 | [-0.583, -0.226]   | <0.001    |     -0.051 | 0.156           |          -0.011 |
| total_weight_g         |    2783.12  |       2436.32  |       850     |          800     |         346.804 | [192, 502]         | <0.001    |      0.071 | <0.001          |           0.034 |
| seller_hist_late_rate  |       0.046 |          0.039 |         0.038 |            0.03  |           0.008 | [0.00663, 0.00861] | <0.001    |      0.221 | <0.001          |           0.156 |

Distributions are skewed, so the Mann-Whitney test and the rank-biserial effect size are the primary read;
Welch's t-test (no equal-variance assumption) is reported for the means.

## 5. Order size
Multi-item orders: 5.90% late vs single-item 7.70%; difference -1.80 pp
(95% CI -2.37 to -1.23 pp), p <0.001.

![freight](figures/eda_freight_ratio_vs_late.png)
![seller](figures/eda_seller_history_vs_late.png)

## 6. Adjusted associations — logistic regression (MLE, Wald CIs)
Reference region: Southeast. n = 74,351, McFadden R² = 0.034.

| term                   |   coef |   std_err | p_value   | OR (95% CI)      |
|:-----------------------|-------:|----------:|:----------|:-----------------|
| intercept              | -2.14  |     0.057 | <0.001    | 0.12 (0.11–0.13) |
| distance_per_500km     |  0.383 |     0.02  | <0.001    | 1.47 (1.41–1.52) |
| freight_ratio_x10      |  0.005 |     0.005 | 0.254     | 1.01 (1.00–1.01) |
| multi_item             | -0.289 |     0.052 | <0.001    | 0.75 (0.68–0.83) |
| approval_delay_per_24h |  0.1   |     0.014 | <0.001    | 1.10 (1.07–1.14) |
| promised_days_per_7d   | -0.33  |     0.018 | <0.001    | 0.72 (0.69–0.74) |
| seller_late_rate_x10   |  0.533 |     0.035 | <0.001    | 1.70 (1.59–1.82) |
| region_Center-West     | -0.098 |     0.066 | 0.133     | 0.91 (0.80–1.03) |
| region_North           | -0.283 |     0.114 | 0.013     | 0.75 (0.60–0.94) |
| region_Northeast       |  0.142 |     0.067 | 0.034     | 1.15 (1.01–1.31) |
| region_South           |  0.009 |     0.044 | 0.838     | 1.01 (0.92–1.10) |

Odds ratios are per unit shown in the term name (e.g. per 500 km, per +10 pp of seller late rate),
holding the other listed variables fixed. Residual confounding (e.g. by season or carrier) is likely.

## 7. Post-outcome check (reviews — never a predictor)
![review](figures/eda_review_scores.png)

## 8. Correlation structure
![corr](figures/eda_correlation.png)

## Limitations
* Observational data; associations may be confounded (season, carrier, route).
* Distance uses ZIP-prefix centroids — straight-line, not road distance.
* Only orders with an observed delivery outcome are analysed (selection bias toward completed orders).
