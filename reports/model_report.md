# Model report — OpsMind AI (opsmind-v1.0)


## Setup
* Task: P(is_late = 1 | features known at `order_approved_at`).
* Chronological split — no shuffling across time:

| split   |   rows | late_rate   | from                | to                  |
|:--------|-------:|:------------|:--------------------|:--------------------|
| train   |  57149 | 6.55%       | 2016-09-15 12:16:38 | 2018-02-28 23:48:19 |
| valid   |  17587 | 10.68%      | 2018-03-01 00:08:30 | 2018-05-14 23:30:45 |
| test    |  21720 | 4.2%        | 2018-05-15 00:11:03 | 2018-08-29 15:10:26 |

* Tuning: grid search with 3-fold expanding-window `TimeSeriesSplit` inside the train period
  (preprocessing fitted per fold inside the Pipeline). Scoring: average precision.
* Selection rule: highest validation PR-AUC among non-baseline models → **XGBoost** {'model__max_depth': 4}.
* The test period was scored once after model and threshold were locked.

## Comparison (all models, same periods)
| model                    |   valid_pr_auc |   valid_roc_auc |   test_pr_auc |   test_roc_auc |   test_precision |   test_recall |   test_f1 |   test_balanced_accuracy |   test_brier |   test_precision_at_10pct |   test_recall_at_10pct |   threshold |   train_seconds |
|:-------------------------|---------------:|----------------:|--------------:|---------------:|-----------------:|--------------:|----------:|-------------------------:|-------------:|--------------------------:|-----------------------:|------------:|----------------:|
| Dummy (prior)            |         0.1068 |          0.5    |        0.042  |         0.5    |           0.042  |        1      |    0.0807 |                   0.5    |       0.0408 |                    0.0414 |                 0.0986 |      0.0655 |          0.7533 |
| Logistic Regression      |         0.2096 |          0.7002 |        0.0795 |         0.6926 |           0.0925 |        0.2158 |    0.1295 |                   0.5614 |       0.0459 |                    0.093  |                 0.2212 |      0.1938 |          9.0595 |
| Random Forest            |         0.2182 |          0.699  |        0.0727 |         0.6884 |           0.0779 |        0.218  |    0.1148 |                   0.5524 |       0.0429 |                    0.0755 |                 0.1796 |      0.1528 |         40.998  |
| XGBoost ✅ selected      |         0.2702 |          0.748  |        0.1172 |         0.7524 |           0.1541 |        0.1227 |    0.1366 |                   0.5466 |       0.0389 |                    0.128  |                 0.3045 |      0.1707 |         14.4866 |
| Neural Net (PyTorch MLP) |         0.2507 |          0.7317 |        0.0639 |         0.6225 |           0.0813 |        0.1588 |    0.1075 |                   0.54   |       0.045  |                    0.0764 |                 0.1818 |      0.2048 |          6.8923 |

Thresholds for non-selected models are each model's own validation top-10% cut-off, so the
operational columns are comparable. Precision/recall@10% rank the test period directly.

## Threshold — operational objective
* Objective: **review capacity = top 10% of orders by predicted risk**.
* Threshold = 90th percentile of validation scores = **0.1707** (Medium-risk cut-off 0.0937;
  F2-optimal reference 0.0783).
* Validation: flags 10.0% of orders, precision 0.309, recall 0.289.
* Test (applied unchanged): flags **3.3%** of orders, precision **0.154**,
  recall **0.123**. Validation had a higher late rate (10.7%) than test
  (4.2%), so a fixed probability cut flags a slightly different share — in operation the
  queue would be re-cut daily to the team's capacity (Precision@10% = 0.128,
  Recall@10% = 0.304).
* Lift: reviewing the top 10% finds late orders at **3.0×** the base rate
  (4.2%).

![pr](figures/pr_test.png) ![roc](figures/roc_test.png)
![capacity](figures/capacity_test.png)
![calibration](figures/calibration_test.png) ![confusion](figures/confusion_test.png)

## Deep-learning benchmark
* Backend: **torch 2.15.0+cpu**; architecture 147 → 128 (ReLU) → 64 (ReLU, dropout 0.2) → 1 logit; BCEWithLogitsLoss, Adam; early stopping on validation loss after
  **12 epochs**; training 6.9s. Same features, preprocessing and split.
* Test PR-AUC **0.0639** vs selected XGBoost **0.1172**;
  ROC-AUC 0.6225 vs 0.7524;
  Brier 0.0450 vs 0.0389.
* Reading: the neural network **underperforms** the selected tree model on this tabular task. With no clear gain,
  the tree model stays the prediction engine: it is cheaper to retrain, better calibrated (lower Brier) and
  simpler to explain. The MLP remains a documented comparison.

## Explainability (SHAP)
Method: **shap.TreeExplainer** (units: log-odds), raw-feature level, test-period sample.
SHAP describes model attribution, **not causation**.

| label                                        |   mean_abs_shap |   share_pct |
|:---------------------------------------------|----------------:|------------:|
| Days left in promise at approval             |          0.6314 |     17.4508 |
| Purchase month                               |          0.5845 |     16.1554 |
| Seller's historical dispatch time (days)     |          0.29   |      8.0147 |
| Customer state                               |          0.2192 |      6.0575 |
| Seller-customer distance (km, straight line) |          0.2073 |      5.7302 |
| Promised delivery window (days)              |          0.2061 |      5.6952 |
| Seller's historical late rate                |          0.1563 |      4.3186 |
| Seller's observed past deliveries            |          0.1193 |      3.2981 |
| Seller dispatch deadline (days)              |          0.114  |      3.1509 |
| Freight charged (R$)                         |          0.1068 |      2.9513 |

![shap bar](figures/shap_global_importance.png)
![shap summary](figures/shap_summary.png)
![waterfall](figures/shap_waterfall_example.png)

## Limitations
* Historical, Brazilian marketplace data (and, in this build, a synthetic replica) — not Amazon data.
* Only orders with an observed delivery outcome are modelled (selection bias).
* Late-rate regimes shift over time (peak seasons); performance on a new period can differ.
* Associations, not causes. Distance is straight-line between ZIP centroids.
* No business-impact claim: savings require a prospective or carefully simulated evaluation.
