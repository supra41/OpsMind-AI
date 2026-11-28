#!/usr/bin/env python3
"""Generate the 7 project notebooks (thin, readable wrappers around src/)."""
import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = """import sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from IPython.display import Image, Markdown, display
pd.set_option("display.max_columns", 50); pd.set_option("display.width", 160)
from src import config"""


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


NOTEBOOKS = {
    "01_data_understanding.ipynb": [
        md("""# 01 · Data understanding
**Goal (Day 1):** understand the raw data before any modelling — shapes, columns, missing values, duplicates,
key uniqueness, table relationships, and which fields are known at the prediction moment.

> If `data/raw/SYNTHETIC_DATA_NOTICE.txt` exists you are looking at the synthetic replica — see `data/README.md`."""),
        code(SETUP),
        code("""files = sorted(config.DATA_RAW.glob("*.csv"))
for file in files:
    df = pd.read_csv(file)
    print(f"\\n--- {file.name} ---")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("Missing values (top 5):"); print(df.isna().sum().sort_values(ascending=False).head(5).to_string())
    print("Duplicate rows:", df.duplicated().sum())"""),
        md("## Audit: keys, foreign keys, timestamps, numeric sanity"),
        code("""from src import data_loader
tables = data_loader.build_raw_database()          # also loads every CSV into SQLite (data/processed/olist.db)
audit = data_loader.run_audit(tables)               # writes reports/data_audit.md
display(audit["profile"])"""),
        code("display(audit['fk']); display(audit['timestamps']); display(audit['numeric'])"),
        code("display(audit['status']); display(audit['missing'].head(15))"),
        md("""## Table relationships
```
customers 1─┐
            └─< orders 1─┬─< order_items >─ products ─ category_translation
                         │        └──────── sellers
                         ├─< payments
                         └─< reviews            (post-outcome — EDA only)
geolocation: many rows per ZIP prefix → average to one centroid per prefix before joining
```
* `orders`↔`customers` is 1:1 (Olist issues a new `customer_id` per order; `customer_unique_id` identifies the person).
* `order_items`, `payments`, `reviews` are **one-to-many** → aggregate to one row per order **before** joining.

## What is known at the prediction moment (t₀ = `order_approved_at`)?
| Known at t₀ | Post-outcome / after t₀ (never a predictor) |
|---|---|
| purchase & approval timestamps, estimated delivery date | `order_delivered_carrier_date` |
| basket: items, prices, freight, product size/weight/category | `order_delivered_customer_date` |
| seller & customer location → distance | `order_status` (final) |
| payment type & installments | review score / comments |
| seller history **of outcomes already observed before t₀** | anything computed from the order's own delivery |"""),
    ],
    "02_eda_and_statistics.ipynb": [
        md("""# 02 · EDA and statistics
Development period only (train + validation). The test period stays unseen until final evaluation.
All findings are **associations**, not causal effects."""),
        code(SETUP),
        code("""from src.feature_engineering import load_order_dataset
from src import stats_analysis as sa
df = load_order_dataset()
dev = df[df.split.isin(["train", "valid"])]
print(f"{len(dev):,} delivered orders in the development period; late rate {dev.is_late.mean():.2%}")"""),
        code("res = sa.run_eda(df)   # tests + figures + reports/statistical_findings.md\nres['overall']"),
        code("display(Image(str(config.FIGURES_DIR / 'eda_monthly_late_rate.png')))\ndisplay(Image(str(config.FIGURES_DIR / 'eda_delay_distribution.png')))"),
        md("## Descriptive statistics"),
        code("res['descriptives'].round(2)"),
        md("## Geography: late rate by state (Wilson 95% CI) and distance"),
        code("display(Image(str(config.FIGURES_DIR / 'eda_late_rate_by_state.png')))\ndisplay(Image(str(config.FIGURES_DIR / 'eda_distance_vs_late.png')))\nres['northeast_vs_rest']"),
        md("## Chi-square tests (effect size = Cramér's V)"),
        code("res['chi_square'].round(4)"),
        md("## Late vs on-time: Welch's t-test and Mann-Whitney U (with effect sizes and CIs)"),
        code("res['numeric_tests'].round(4)"),
        md("## Order size (two-proportion test)"),
        code("res['order_size']"),
        md("## Adjusted associations — logistic regression (odds ratios with 95% CI)"),
        code("lg = res['logit']; print('McFadden R2 =', round(lg.attrs['mcfadden_r2'], 3)); lg.round(4)"),
        code("for f in ['eda_freight_ratio_vs_late.png', 'eda_seller_history_vs_late.png', 'eda_review_scores.png', 'eda_correlation.png']:\n    display(Image(str(config.FIGURES_DIR / f)))"),
        md("""## Take-aways
* With ~70k orders almost every test is "significant" — read **effect sizes** (Cramér's V, rank-biserial, odds ratios).
* Seller history and distance carry the strongest associations; region effects remain after adjustment.
* Late-rate regimes shift over time (peak seasons) — a reason for chronological validation.
* Full write-up: `reports/statistical_findings.md`."""),
    ],
    "03_feature_engineering.ipynb": [
        md("""# 03 · Feature engineering (SQL + point-in-time seller history)
1. `sql/build_order_dataset.sql` — CTEs, GROUP BY aggregation of one-to-many tables, window functions,
   CASE WHEN, COALESCE, timestamp arithmetic, Haversine distance (Python UDF registered in SQLite).
2. Historical seller features from outcomes observed **strictly before** each order's approval (`merge_asof`).
3. Join validation, leakage audit, data dictionary, chronological split."""),
        code(SETUP),
        code("print((config.SQL_DIR / 'build_order_dataset.sql').read_text(encoding='utf-8')[:3500])"),
        code("""from src import data_loader, feature_engineering as fe
tables = data_loader.load_raw_tables()
df = fe.build_dataset(tables)       # raises if a join/leakage check fails
print(df.shape)"""),
        md("## Join validation — one row per order, totals reconcile"),
        code("fe.validate_joins(df, tables)"),
        md("## Point-in-time seller history — a worked example"),
        code("""toy = pd.DataFrame([
    ("o1", "A", "2018-01-01 10:00", "2018-01-02", "2018-01-10 10:00", "delivered", "2018-01-05"),
    ("o2", "A", "2018-01-05 10:00", "2018-01-06", "2018-01-07 10:00", "delivered", "2018-01-20"),
    ("o3", "A", "2018-01-11 10:00", "2018-01-12", "2018-01-15 10:00", "delivered", "2018-01-30")],
    columns=["order_id", "seller_id", "approved_ts", "carrier_ts", "delivered_ts", "order_status", "estimated_date"])
fe.seller_history_features(toy, prior_strength=0)
# o2 sees no history: o1 was approved earlier but only DELIVERED (outcome known) after o2's approval."""),
        md("## Choosing the chronological cut-offs"),
        code("""el = df[df.eligible == 1]
m = el.groupby(el.approved_ts.dt.to_period("M")).agg(orders=("order_id", "size"), late_rate=("is_late", "mean"))
m["cum_share"] = m.orders.cumsum() / m.orders.sum()
m.round(3)"""),
        code("""print("TRAIN_END =", config.TRAIN_END, "| VALID_END =", config.VALID_END)
el.groupby("split").agg(orders=("order_id", "size"), late_rate=("is_late", "mean"),
                        first=("approved_ts", "min"), last=("approved_ts", "max")).loc[["train", "valid", "test"]]"""),
        md("## Data dictionary and leakage audit"),
        code("pd.read_csv(config.REPORTS_DIR / 'data_dictionary.csv')"),
        code("print((config.REPORTS_DIR / 'join_validation_and_leakage.md').read_text(encoding='utf-8')[:2500])"),
    ],
    "04_ml_model_training.ipynb": [
        md("""# 04 · Machine-learning model training
Dummy → Logistic Regression → Random Forest → XGBoost (HistGradientBoosting fallback if xgboost is missing).
* Preprocessing (imputation, scaling, one-hot with `handle_unknown='ignore'`) lives **inside** the Pipeline.
* Hyper-parameters: expanding-window `TimeSeriesSplit` inside the train period, scored by average precision.
* Selection: validation PR-AUC. Threshold: validation, review-capacity objective. Test: scored once."""),
        code(SETUP),
        code("""from src.feature_engineering import load_order_dataset
from src import train
df = load_order_dataset()
for name, (est, grid) in train.model_specs().items():
    print(f"{name:28s} grid={grid}")"""),
        code("""out = train.train_all(df)          # ~1-3 minutes
card = train.save_artifacts(out)
print("Selected:", card["model_name"], card["best_params"])
print("Thresholds:", {k: round(v, 4) if isinstance(v, float) else v for k, v in card["thresholds"].items()})"""),
        code("""comp = pd.read_csv(config.REPORTS_DIR / "model_comparison.csv")
comp[["model", "selected", "cv_pr_auc", "valid_pr_auc", "valid_roc_auc", "train_seconds", "best_params"]].round(4)"""),
        md("""## Logistic-regression coefficients (interpretable baseline)
Standardised numeric inputs, so coefficient size is comparable across numeric features."""),
        code("""from src.preprocessing import transformed_to_raw_map
lr = out["results"]["Logistic Regression"]["pipeline"]
names = lr.named_steps["prep"].get_feature_names_out()
coef = pd.Series(lr.named_steps["model"].coef_[0], index=names)
coef.reindex(coef.abs().sort_values(ascending=False).index).head(15).round(3)"""),
    ],
    "05_model_evaluation.ipynb": [
        md("""# 05 · Model evaluation
All models on the same validation and test periods. Metrics: precision, recall, F1, ROC-AUC, PR-AUC,
balanced accuracy, Brier score, and the operational **precision/recall when reviewing the top 10%**."""),
        code(SETUP),
        code("""from src.train import load_model
from src import evaluate as ev
pipeline, card = load_model()
comp = pd.read_csv(config.REPORTS_DIR / "model_comparison.csv")
cols = ["model", "selected", "test_pr_auc", "test_roc_auc", "test_precision", "test_recall", "test_f1",
        "test_balanced_accuracy", "test_brier", "test_precision_at_10pct", "test_recall_at_10pct", "threshold"]
comp[cols].round(4)"""),
        md("## Threshold: chosen on validation for a 10% review capacity"),
        code("""t = card["test_metrics"]; th = card["thresholds"]
print(f"Threshold {th['capacity']:.4f}  ({th['objective']})")
print(f"Test: flags {t['flagged_share']:.1%}, precision {t['precision']:.3f}, recall {t['recall']:.3f}")
print(f"Top-10% queue: precision {t['precision_at_10pct']:.3f} = {t['precision_at_10pct']/t['prevalence']:.1f}x the base rate {t['prevalence']:.1%}")"""),
        code("""preds = pd.read_csv(config.REPORTS_DIR / "predictions_valid_test.csv")
test = preds[preds.split == "test"]
sel = card["model_name"]
for share in (0.05, 0.10, 0.20):
    p, r = ev.precision_recall_at_k(test.y, test[sel], share)
    print(f"review top {share:.0%}: precision {p:.3f}, recall {r:.3f}")"""),
        code("for f in ['pr_test.png', 'roc_test.png', 'calibration_test.png', 'confusion_test.png', 'capacity_test.png']:\n    display(Image(str(config.FIGURES_DIR / f)))"),
        md("## Report\nThe full write-up (with limitations) is `reports/model_report.md`."),
    ],
    "06_pytorch_experiment.ipynb": [
        md("""# 06 · PyTorch experiment
Feed-forward network (128 → 64 + dropout → 1 logit), BCEWithLogitsLoss, Adam, early stopping, fixed seeds —
same features, preprocessing and chronological split as the classical models. The goal is to **test** whether a
neural network adds value on tabular data, not to force it to win. Without PyTorch an equivalent scikit-learn
MLP runs instead and the report says so."""),
        code(SETUP),
        code("""from src import dl_model
from src.feature_engineering import load_order_dataset
print("PyTorch available:", dl_model.HAS_TORCH)
df = load_order_dataset()
dl = dl_model.run_dl_experiment(df)
dl_model.append_to_reports(dl)
print(dl["name"], "| epochs:", dl["epochs"], "| seconds:", round(dl["train_seconds"], 1))"""),
        code("""import matplotlib.pyplot as plt
plt.plot(range(1, len(dl["val_loss_history"]) + 1), dl["val_loss_history"], marker="o")
plt.xlabel("epoch"); plt.ylabel("validation log-loss"); plt.title("Early stopping"); plt.show()"""),
        code("""comp = pd.read_csv(config.REPORTS_DIR / "model_comparison.csv")
comp[["model", "test_pr_auc", "test_roc_auc", "test_brier", "test_precision_at_10pct", "train_seconds"]].round(4)"""),
        md("""## Discussion prompts
* Gradient-boosted trees usually match or beat MLPs on tabular data: they handle heterogeneous scales,
  monotone thresholds and interactions without heavy preprocessing.
* Compare calibration (Brier) and cost (training time, tuning effort, interpretability) — not just PR-AUC."""),
    ],
    "07_shap_analysis.ipynb": [
        md("""# 07 · SHAP analysis
Global and per-order explanations at raw-feature level (one-hot columns summed back to their feature).
Uses `shap.TreeExplainer` when available, else a Monte-Carlo Shapley estimator. **Attribution ≠ causation.**"""),
        code(SETUP),
        code("""from src.feature_engineering import load_order_dataset
from src.train import load_model
from src.explainability import OrderExplainer, global_importance, waterfall_figure
df = load_order_dataset(); pipeline, card = load_model()
explainer = OrderExplainer(pipeline, df[df.split == "train"])
print("backend:", explainer.backend, "| units:", explainer.units, "| baseline:", round(explainer.base_value, 4))"""),
        code("""sample = df[df.split == "test"].sample(300, random_state=0)
sv = explainer.shap_values(sample[config.FEATURES])
global_importance(sv).head(12).round(4)"""),
        code("display(Image(str(config.FIGURES_DIR / 'shap_summary.png')))"),
        md("## One order: structured explanation (this is the evidence the LLM receives)"),
        code("""test = df[df.split == "test"].copy()
test["p"] = pipeline.predict_proba(test[config.FEATURES])[:, 1]
row = test.sort_values("p", ascending=False).head(1)
expl = explainer.explain_order(row, card["thresholds"], order_id=row.order_id.iloc[0])
import json; print(json.dumps(expl, indent=1))"""),
        code("fig = waterfall_figure(expl); display(fig)"),
        md("## LLM communication layer (falls back to a template without an API key)"),
        code("""from src.llm_assistant import explain_order, LLMClient
res = explain_order(expl, LLMClient.from_env())
print(json.dumps(res, indent=1))"""),
    ],
}


def main():
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                          "language_info": {"name": "python"}},
              "nbformat": 4, "nbformat_minor": 5}
        (NB_DIR / name).write_text(encoding="utf-8", data=json.dumps(nb, indent=1))
        print("wrote", name)


if __name__ == "__main__":
    main()
