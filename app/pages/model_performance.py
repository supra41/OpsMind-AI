import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.common import load_card, load_comparison, load_global_importance, require_store, synthetic_banner  # noqa: E402
from src import config  # noqa: E402

require_store()
st.title("Model Performance")
synthetic_banner()
card = load_card()
comp = load_comparison()
t = card["test_metrics"]

st.markdown(f"Selected model: **{card['model_name']}** `{json.dumps(card['best_params'])}` — "
            f"{card['selection_rule']}. Test period scored once after selection.")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Test PR-AUC", f"{t['pr_auc']:.3f}", help=f"Base rate {t['prevalence']:.1%}")
k2.metric("Test ROC-AUC", f"{t['roc_auc']:.3f}")
k3.metric("Precision @ top 10%", f"{t['precision_at_10pct']:.1%}")
k4.metric("Recall @ top 10%", f"{t['recall_at_10pct']:.1%}")
k5.metric("Brier score", f"{t['brier']:.4f}")

st.subheader("Model comparison")
cols = ["model", "valid_pr_auc", "test_pr_auc", "test_roc_auc", "test_precision", "test_recall", "test_f1",
        "test_balanced_accuracy", "test_brier", "test_precision_at_10pct", "test_recall_at_10pct", "threshold", "train_seconds"]
show = comp[cols].copy()
show.insert(1, "selected", comp.selected.astype(bool))
st.dataframe(show.round(4), hide_index=True)

st.subheader("Chronological split")
st.dataframe(pd.DataFrame(card["split"]).T, )

th = card["thresholds"]
st.subheader("Decision threshold")
st.markdown(f"* Objective: **{th['objective']}** → threshold **{th['capacity']:.4f}** (chosen on validation).\n"
            f"* Medium-risk cut-off: {th['medium']:.4f} (top 30%). F2-optimal reference: {th['f2']:.4f}.\n"
            f"* On test the fixed threshold flags {t['flagged_share']:.1%} of orders: precision {t['precision']:.3f}, "
            f"recall {t['recall']:.3f}.")

fig = config.FIGURES_DIR
tabs = st.tabs(["Precision–recall", "ROC", "Calibration", "Confusion matrix", "Review capacity", "SHAP"])
with tabs[0]:
    st.image(str(fig / "pr_test.png"))
with tabs[1]:
    st.image(str(fig / "roc_test.png"))
with tabs[2]:
    st.image(str(fig / "calibration_test.png"))
with tabs[3]:
    st.image(str(fig / "confusion_test.png"))
with tabs[4]:
    st.image(str(fig / "capacity_test.png"))
with tabs[5]:
    st.image(str(fig / "shap_summary.png"))
    st.dataframe(load_global_importance().round(4), hide_index=True)
    st.caption("SHAP attributions describe the model, not causal effects.")

with st.expander("Full model report"):
    rep = (config.REPORTS_DIR / "model_report.md").read_text(encoding="utf-8")
    st.markdown(rep.split("![")[0])
