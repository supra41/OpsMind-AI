"""Train and compare classical models with chronological validation.

Protocol
* Hyper-parameters: GridSearchCV with an expanding-window TimeSeriesSplit INSIDE the train period
  (preprocessing is part of the Pipeline, so it is fitted on each training fold only).
* Model selection: highest PR-AUC (average precision) on the validation period.
* Threshold: chosen on validation scores from the review-capacity objective.
* Test period: scored once, after the model and threshold are locked.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from src import config
from src.evaluate import choose_thresholds, compute_metrics
from src.preprocessing import build_preprocessor, split_frames

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:  # pragma: no cover - depends on environment
    HAS_XGB = False


def model_specs(seed: int = config.SEED, n_jobs: int = 2) -> dict:
    """name -> (estimator, param grid). Probabilities are left un-weighted (no class weights) so they
    stay calibrated; class imbalance is handled by the threshold and imbalance-aware metrics."""
    specs = {
        "Dummy (prior)": (DummyClassifier(strategy="prior"), {}),
        "Logistic Regression": (LogisticRegression(max_iter=3000), {"model__C": [0.05, 0.5, 2.0]}),
        "Random Forest": (RandomForestClassifier(n_estimators=200, max_features="sqrt", n_jobs=n_jobs, random_state=seed),
                          {"model__min_samples_leaf": [10, 30]}),
    }
    if HAS_XGB:
        specs["XGBoost"] = (XGBClassifier(n_estimators=400, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                          min_child_weight=5, reg_lambda=1.0, tree_method="hist", eval_metric="aucpr",
                                          n_jobs=n_jobs, random_state=seed),
                            {"model__max_depth": [4, 6]})
    else:
        # Fallback used when xgboost is not installed: same family (histogram gradient boosting)
        specs["Gradient Boosting (HistGB)"] = (
            HistGradientBoostingClassifier(learning_rate=0.05, max_iter=400, l2_regularization=1.0, random_state=seed),
            {"model__max_depth": [4, 6]})
    return specs


def make_pipeline(estimator) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("model", estimator)])


def tune_and_fit(name, estimator, grid, X, y, n_splits: int = 3):
    pipe = make_pipeline(estimator)
    t0 = time.perf_counter()
    if grid:
        search = GridSearchCV(pipe, grid, cv=TimeSeriesSplit(n_splits=n_splits), scoring="average_precision",
                              n_jobs=1, refit=True, error_score="raise")
        search.fit(X, y)
        fitted, best, cv_ap = search.best_estimator_, search.best_params_, search.best_score_
    else:
        fitted, best, cv_ap = pipe.fit(X, y), {}, np.nan
    return fitted, best, float(cv_ap), time.perf_counter() - t0


def train_all(df: pd.DataFrame, verbose: bool = True) -> dict:
    splits = split_frames(df)
    (Xtr, ytr, _), (Xva, yva, mva), (Xte, yte, mte) = splits["train"], splits["valid"], splits["test"]
    results = {}
    for name, (est, grid) in model_specs().items():
        fitted, best, cv_ap, secs = tune_and_fit(name, est, grid, Xtr, ytr)
        pva = fitted.predict_proba(Xva)[:, 1]
        results[name] = {"pipeline": fitted, "best_params": best, "cv_pr_auc": cv_ap, "train_seconds": secs,
                         "p_valid": pva, "valid_pr_auc": average_precision_score(yva, pva)}
        if verbose:
            print(f"  {name:28s} cv AP={cv_ap:.4f}  valid AP={results[name]['valid_pr_auc']:.4f}  ({secs:.0f}s) {best}")

    candidates = {n: r for n, r in results.items() if not n.startswith("Dummy")}
    selected = max(candidates, key=lambda n: candidates[n]["valid_pr_auc"])
    thresholds = choose_thresholds(yva, results[selected]["p_valid"])

    # ---- test set: scored once, after selection & threshold are locked ----
    for name, r in results.items():
        r["p_test"] = r["pipeline"].predict_proba(Xte)[:, 1]
        thr = thresholds["capacity"] if name == selected else float(np.quantile(r["p_valid"], 1 - config.REVIEW_CAPACITY))
        r["threshold"] = thr
        r["valid_metrics"] = compute_metrics(yva, r["p_valid"], thr)
        r["test_metrics"] = compute_metrics(yte, r["p_test"], thr)

    preds = pd.concat([
        mva.assign(split="valid", y=yva, **{n: r["p_valid"] for n, r in results.items()}),
        mte.assign(split="test", y=yte, **{n: r["p_test"] for n, r in results.items()}),
    ], ignore_index=True)
    return {"results": results, "selected": selected, "thresholds": thresholds, "predictions": preds,
            "splits": splits}


def save_artifacts(out: dict) -> dict:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    sel = out["selected"]
    r = out["results"][sel]
    splits = out["splits"]
    card = {
        "model_version": config.MODEL_VERSION,
        "model_name": sel,
        "best_params": {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in r["best_params"].items()},
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prediction_moment": config.PREDICTION_MOMENT,
        "features": config.FEATURES,
        "split": {s: {"rows": len(splits[s][1]), "late_rate": float(np.mean(splits[s][1])),
                      "from": str(splits[s][2][config.TIME_COL].min()), "to": str(splits[s][2][config.TIME_COL].max())}
                  for s in ("train", "valid", "test")},
        "thresholds": out["thresholds"],
        "valid_metrics": r["valid_metrics"],
        "test_metrics": r["test_metrics"],
        "selection_rule": "highest validation PR-AUC among non-baseline models",
        "xgboost_available": HAS_XGB,
        "seed": config.SEED,
    }
    joblib.dump({"pipeline": r["pipeline"], "card": card}, config.MODELS_DIR / "opsmind_model.joblib")
    (config.MODELS_DIR / "model_card.json").write_text(encoding="utf-8", data=json.dumps(card, indent=2, default=float))
    out["predictions"].to_csv(config.REPORTS_DIR / "predictions_valid_test.csv", index=False)
    rows = []
    for n, rr in out["results"].items():
        rows.append({"model": n, "selected": n == sel, "threshold": rr["threshold"], "cv_pr_auc": rr["cv_pr_auc"],
                     "train_seconds": rr["train_seconds"], "best_params": json.dumps(rr["best_params"]),
                     **{f"valid_{k}": v for k, v in rr["valid_metrics"].items()},
                     **{f"test_{k}": v for k, v in rr["test_metrics"].items()}})
    pd.DataFrame(rows).to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
    return card


def load_model() -> tuple[Pipeline, dict]:
    obj = joblib.load(config.MODELS_DIR / "opsmind_model.joblib")
    return obj["pipeline"], obj["card"]
