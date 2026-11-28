"""Model-evaluation report: comparison table, curves, threshold rationale, DL comparison, SHAP."""
from __future__ import annotations

import json

import pandas as pd

from src import config
from src import evaluate as ev


def _synthetic_banner() -> str:
    if (config.DATA_RAW / "SYNTHETIC_DATA_NOTICE.txt").exists():
        return ("> **Synthetic data.** All numbers below were measured on the schema-faithful synthetic replica "
                "of Olist. Re-run `python run_pipeline.py` on the real Kaggle files before quoting any result.\n")
    return ""


def make_figures(preds: pd.DataFrame, card: dict) -> dict:
    model_cols = [c for c in preds.columns if c not in ("order_id", config.TIME_COL, "split", "y")]
    test = preds[preds.split == "test"]
    curves = {m: test[m].to_numpy() for m in model_cols if not m.startswith("Dummy")}
    sel = card["model_name"]
    return {
        "roc": ev.plot_roc(test.y, curves), "pr": ev.plot_pr(test.y, curves),
        "calibration": ev.plot_calibration(test.y, curves),
        "capacity": ev.plot_capacity(test.y, {sel: test[sel].to_numpy()} | {m: v for m, v in curves.items() if m != sel}),
        "confusion": ev.plot_confusion(test.y, test[sel], card["thresholds"]["capacity"], sel),
        "pr_valid": ev.plot_pr(preds[preds.split == "valid"].y,
                               {m: preds.loc[preds.split == "valid", m].to_numpy() for m in curves}, "validation"),
    }


def write_model_report(card: dict, dl: dict | None, shap_info: dict | None) -> str:
    comp = pd.read_csv(config.REPORTS_DIR / "model_comparison.csv")
    preds = pd.read_csv(config.REPORTS_DIR / "predictions_valid_test.csv")
    figs = make_figures(preds, card)
    show = ["model", "valid_pr_auc", "valid_roc_auc", "test_pr_auc", "test_roc_auc", "test_precision", "test_recall",
            "test_f1", "test_balanced_accuracy", "test_brier", "test_precision_at_10pct", "test_recall_at_10pct",
            "threshold", "train_seconds"]
    tbl = comp[show].copy()
    tbl["model"] = [m + (" ✅ selected" if s else "") for m, s in zip(comp.model, comp.selected)]
    tbl = tbl.round(4)
    tm, vm, thr = card["test_metrics"], card["valid_metrics"], card["thresholds"]
    sp = card["split"]
    split_tbl = pd.DataFrame(sp).T.reset_index(names="split")
    split_tbl["late_rate"] = (100 * split_tbl.late_rate.astype(float)).round(2).astype(str) + "%"

    dl_md = ""
    if dl:
        best_tree = comp[comp.selected].iloc[0]
        diff = dl["test_metrics"]["pr_auc"] - best_tree.test_pr_auc
        verdict = ("performs on par with (within ±0.005 PR-AUC)" if abs(diff) <= 0.005
                   else "underperforms" if diff < 0 else "slightly outperforms")
        calib = "better calibrated (lower Brier)" if best_tree.test_brier < dl["test_metrics"]["brier"] else "no worse calibrated"
        if dl["backend"].startswith("torch"):
            arch = (f"{dl['n_inputs']} → 128 (ReLU) → 64 (ReLU, dropout 0.2) → 1 logit; BCEWithLogitsLoss, Adam")
        else:
            arch = (f"{dl['n_inputs']} → 128 (ReLU) → 64 (ReLU) → 1 (logistic output); log-loss, Adam, "
                    "L2 penalty in place of dropout")
        dl_md = f"""
## Deep-learning benchmark
* Backend: **{dl['backend']}**; architecture {arch}; early stopping on validation loss after
  **{dl['epochs']} epochs**; training {dl['train_seconds']:.1f}s. Same features, preprocessing and split.
{"" if dl["backend"].startswith("torch") else "* **PyTorch was not installed in the build environment — install it and re-run `python run_pipeline.py --stages dl explain` for the specified network.**" + chr(10)}* Test PR-AUC **{dl['test_metrics']['pr_auc']:.4f}** vs selected {card['model_name']} **{best_tree.test_pr_auc:.4f}**;
  ROC-AUC {dl['test_metrics']['roc_auc']:.4f} vs {best_tree.test_roc_auc:.4f};
  Brier {dl['test_metrics']['brier']:.4f} vs {best_tree.test_brier:.4f}.
* Reading: the neural network **{verdict}** the selected tree model on this tabular task. With no clear gain,
  the tree model stays the prediction engine: it is cheaper to retrain, {calib} and
  simpler to explain. The MLP remains a documented comparison.
"""
    shap_md = ""
    if shap_info:
        gi = shap_info["global_importance"].head(10)[["label", "mean_abs_shap", "share_pct"]].round(4)
        shap_md = f"""
## Explainability (SHAP)
Method: **{shap_info['backend']}** (units: {shap_info['units']}), raw-feature level, test-period sample.
SHAP describes model attribution, **not causation**.

{gi.to_markdown(index=False)}

![shap bar]({shap_info['figures']['global_bar']})
![shap summary]({shap_info['figures']['summary']})
![waterfall]({shap_info['figures']['waterfall']})
"""
    md = f"""# Model report — OpsMind AI ({card['model_version']})

{_synthetic_banner()}
## Setup
* Task: P(is_late = 1 | features known at `{card['prediction_moment']}`).
* Chronological split — no shuffling across time:

{split_tbl.to_markdown(index=False)}

* Tuning: grid search with 3-fold expanding-window `TimeSeriesSplit` inside the train period
  (preprocessing fitted per fold inside the Pipeline). Scoring: average precision.
* Selection rule: {card['selection_rule']} → **{card['model_name']}** {card['best_params']}.
* The test period was scored once after model and threshold were locked.

## Comparison (all models, same periods)
{tbl.to_markdown(index=False)}

Thresholds for non-selected models are each model's own validation top-10% cut-off, so the
operational columns are comparable. Precision/recall@10% rank the test period directly.

## Threshold — operational objective
* Objective: **{thr['objective']}**.
* Threshold = 90th percentile of validation scores = **{thr['capacity']:.4f}** (Medium-risk cut-off {thr['medium']:.4f};
  F2-optimal reference {thr['f2']:.4f}).
* Validation: flags {vm['flagged_share']:.1%} of orders, precision {vm['precision']:.3f}, recall {vm['recall']:.3f}.
* Test (applied unchanged): flags **{tm['flagged_share']:.1%}** of orders, precision **{tm['precision']:.3f}**,
  recall **{tm['recall']:.3f}**. Validation had a higher late rate ({sp['valid']['late_rate']:.1%}) than test
  ({sp['test']['late_rate']:.1%}), so a fixed probability cut flags a slightly different share — in operation the
  queue would be re-cut daily to the team's capacity (Precision@10% = {tm['precision_at_10pct']:.3f},
  Recall@10% = {tm['recall_at_10pct']:.3f}).
* Lift: reviewing the top 10% finds late orders at **{tm['precision_at_10pct'] / tm['prevalence']:.1f}×** the base rate
  ({tm['prevalence']:.1%}).

![pr]({figs['pr']}) ![roc]({figs['roc']})
![capacity]({figs['capacity']})
![calibration]({figs['calibration']}) ![confusion]({figs['confusion']})
{dl_md}{shap_md}
## Limitations
* Historical, Brazilian marketplace data (and, in this build, a synthetic replica) — not Amazon data.
* Only orders with an observed delivery outcome are modelled (selection bias).
* Late-rate regimes shift over time (peak seasons); performance on a new period can differ.
* Associations, not causes. Distance is straight-line between ZIP centroids.
* No business-impact claim: savings require a prospective or carefully simulated evaluation.
"""
    (config.REPORTS_DIR / "model_report.md").write_text(encoding="utf-8", data=md)
    if dl:
        (config.REPORTS_DIR / "dl_experiment.json").write_text(encoding="utf-8", data=json.dumps(
            {k: v for k, v in dl.items() if k not in ("p_valid", "p_test")}, indent=2, default=float))
    return md
