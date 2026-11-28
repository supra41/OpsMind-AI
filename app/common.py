"""Shared loaders for the Streamlit app (cached)."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config  # noqa: E402

DISCLAIMER = ("Demonstration over historical data — not a live order-monitoring system. "
              "Predictions are probabilities, not confirmed delays.")


def require_store():
    if not config.APP_DB.exists():
        st.error("No prediction store found. Run `python run_pipeline.py` (add `--synthetic` to generate data) first.")
        st.stop()


def synthetic_banner():
    if (config.DATA_RAW / "SYNTHETIC_DATA_NOTICE.txt").exists():
        st.info("Running on the **synthetic Olist replica**. Replace data/raw with the real Kaggle files and "
                "re-run the pipeline for real results.", icon=":material/info:")


@st.cache_data(show_spinner=False)
def load_predictions() -> pd.DataFrame:
    with sqlite3.connect(config.APP_DB) as con:
        df = pd.read_sql_query("SELECT * FROM predictions", con)
    for c in ("purchase_ts", "approved_ts"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_card() -> dict:
    with sqlite3.connect(config.APP_DB) as con:
        return json.loads(con.execute("SELECT card_json FROM model_card").fetchone()[0])


@st.cache_data(show_spinner=False)
def load_comparison() -> pd.DataFrame:
    return pd.read_csv(config.REPORTS_DIR / "model_comparison.csv")


@st.cache_data(show_spinner=False)
def load_global_importance() -> pd.DataFrame:
    return pd.read_csv(config.REPORTS_DIR / "shap_global_importance.csv")


@st.cache_resource(show_spinner=False)
def load_model():
    from src.train import load_model as _lm
    return _lm()


@st.cache_resource(show_spinner=False)
def load_features() -> pd.DataFrame:
    from src.feature_engineering import load_order_dataset
    return load_order_dataset().set_index("order_id")


@st.cache_resource(show_spinner=False)
def get_explainer():
    from src.explainability import OrderExplainer
    pipeline, _ = load_model()
    bg = pd.read_csv(config.MODELS_DIR / "explainer_background.csv")
    return OrderExplainer(pipeline, bg, n_background=len(bg))


def stored_explanation(order_id: str) -> dict | None:
    with sqlite3.connect(config.APP_DB) as con:
        r = con.execute("SELECT explanation_json FROM explanations WHERE order_id = ?", (order_id,)).fetchone()
    return json.loads(r[0]) if r else None


def explain(order_id: str) -> dict | None:
    """Stored explanation if available, otherwise computed live with the explainer."""
    e = stored_explanation(order_id)
    if e:
        return e
    feats = load_features()
    if order_id not in feats.index:
        return None
    _, card = load_model()
    return get_explainer().explain_order(feats.loc[[order_id]], card["thresholds"], order_id=order_id,
                                         model_version=card["model_version"])


def fmt_pct(x: float) -> str:
    return f"{x:.1%}"
