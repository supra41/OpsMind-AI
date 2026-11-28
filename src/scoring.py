"""Score eligible orders and write the application data store (SQLite) used by the dashboard
and the assistant. The assistant answers questions about predictions by QUERYING this store —
it never asks the LLM to guess a prediction."""
from __future__ import annotations

import json
import sqlite3

import numpy as np
import pandas as pd

from src import config
from src.evaluate import risk_category
from src.explainability import OrderExplainer, format_value, global_importance, plot_beeswarm, plot_global_bar, plot_waterfall

STORE_COLS = ["order_id", "split", "purchase_ts", "approved_ts", "estimated_date", "customer_state", "customer_region",
              "seller_state", "product_category", "payment_type", "item_count", "seller_count", "total_price",
              "total_freight", "distance_km", "seller_hist_late_rate", "promised_delivery_days", "is_late"]


def build_store(df: pd.DataFrame, pipeline, card: dict, n_explain_extra: int = 500, n_global: int = 600,
                seed: int = config.SEED) -> dict:
    thr = card["thresholds"]
    df = df.copy()
    df["late_probability"] = pipeline.predict_proba(df[config.FEATURES])[:, 1]
    df["risk_category"] = risk_category(df.late_probability, thr)
    df["model_version"] = card["model_version"]
    preds = df[STORE_COLS + ["late_probability", "risk_category", "model_version"]].copy()
    for c in ("purchase_ts", "approved_ts", "estimated_date"):
        preds[c] = preds[c].astype(str)

    # Explainer background = training period (what the model learned from)
    train_part = df[df.split == "train"]
    explainer = OrderExplainer(pipeline, train_part)
    explainer.background.to_csv(config.MODELS_DIR / "explainer_background.csv", index=False)   # same rows the app uses

    # Pre-compute explanations: every High-risk test order + a random sample of the rest
    test = df[df.split == "test"]
    high = test[test.risk_category == "High"]
    rest = test[test.risk_category != "High"].sample(min(n_explain_extra, (test.risk_category != "High").sum()), random_state=seed)
    to_explain = pd.concat([high, rest])
    sv = explainer.shap_values(to_explain[config.FEATURES])
    expl_rows = []
    for idx, r in to_explain.iterrows():
        contrib = sv.loc[idx].sort_values(key=np.abs, ascending=False).head(6)
        factors = [{"feature": f, "label": config.FEATURE_LABELS.get(f, f),
                    "value": format_value(f, r[f]),
                    "contribution": round(float(c), 5), "direction": "increases risk" if c > 0 else "decreases risk"}
                   for f, c in contrib.items() if abs(c) > 1e-9]
        expl_rows.append((r.order_id, json.dumps({
            "order_id": r.order_id, "model_version": card["model_version"],
            "late_probability": round(float(r.late_probability), 4), "risk_category": r.risk_category,
            "baseline_probability": round(explainer.base_value, 4), "explanation_method": explainer.backend,
            "contribution_units": explainer.units, "top_factors": factors})))

    # Global SHAP on a random test-period sample
    g_sample = test.sample(min(n_global, len(test)), random_state=seed)
    g_sv = explainer.shap_values(g_sample[config.FEATURES])
    gi = global_importance(g_sv)
    gi.to_csv(config.REPORTS_DIR / "shap_global_importance.csv", index=False)
    figs = {"global_bar": plot_global_bar(g_sv, explainer.units),
            "summary": plot_beeswarm(g_sv, g_sample, explainer.units)}
    top_order = high.sort_values("late_probability", ascending=False).iloc[[0]]
    example = explainer.explain_order(top_order, thr, order_id=top_order.order_id.iloc[0])
    figs["waterfall"] = plot_waterfall(example)
    (config.REPORTS_DIR / "shap_example_order.json").write_text(encoding="utf-8", data=json.dumps(example, indent=2))

    config.APP_DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(config.APP_DB) as con:
        preds.to_sql("predictions", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS ix_pred_order ON predictions(order_id)")
        con.execute("DROP TABLE IF EXISTS explanations")
        con.execute("CREATE TABLE explanations (order_id TEXT PRIMARY KEY, explanation_json TEXT)")
        con.executemany("INSERT INTO explanations VALUES (?, ?)", expl_rows)
        gi.to_sql("global_importance", con, if_exists="replace", index=False)
        con.execute("DROP TABLE IF EXISTS model_card")
        con.execute("CREATE TABLE model_card (card_json TEXT)")
        con.execute("INSERT INTO model_card VALUES (?)", (json.dumps(card, default=float),))
    return {"n_scored": len(preds), "n_explained": len(expl_rows), "backend": explainer.backend,
            "units": explainer.units, "global_importance": gi, "figures": figs, "example": example}
