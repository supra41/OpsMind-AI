import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.common import (DISCLAIMER, explain, load_card, load_features, load_model, load_predictions,  # noqa: E402
                        require_store, synthetic_banner)
from src import config  # noqa: E402
from src.explainability import format_value, waterfall_figure  # noqa: E402
from src.llm_assistant import LLMClient, explain_order  # noqa: E402

require_store()
st.title("Order Analysis")
st.caption(DISCLAIMER)
synthetic_banner()

preds = load_predictions()
card = load_card()
queue = preds[(preds.split == "test") & (preds.risk_category == "High")].sort_values("late_probability", ascending=False)

c1, c2 = st.columns([2, 1])
default = st.session_state.get("order_id", queue.order_id.iloc[0] if len(queue) else preds.order_id.iloc[0])
typed = c1.text_input("Order ID (full or first 8+ characters)", value=default).strip().lower()
picked = c2.selectbox("…or pick from the high-risk queue", ["—"] + queue.order_id.head(100).tolist())
ref = picked if picked != "—" else typed

match = preds[preds.order_id.str.startswith(ref)] if len(ref) >= 8 else preds.iloc[0:0]
if match.empty:
    st.warning("No eligible order matches that ID. Only delivered orders with an observed outcome are scored.")
    st.stop()
if len(match) > 1:
    st.warning("Several orders match that prefix — paste more characters.")
    st.dataframe(match[["order_id", "split", "late_probability"]], hide_index=True)
    st.stop()
row = match.iloc[0]
st.session_state["order_id"] = row.order_id

with st.spinner("Explaining prediction…"):
    expl = explain(row.order_id)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Predicted late probability", f"{row.late_probability:.1%}")
m2.metric("Risk category", row.risk_category)
m3.metric("Baseline (average order)", f"{expl['baseline_probability']:.1%}" if expl else "—")
m4.metric("Observed outcome (historical)", "Late" if row.is_late == 1 else "On time",
          help="Shown for evaluation only; the model did not see it.")
st.caption(f"Order `{row.order_id}` · period: {row.split} · approved {row.approved_ts:%Y-%m-%d %H:%M} · "
           f"model {row.model_version}")

left, right = st.columns([3, 2])
with left:
    st.subheader("Why the model scored it this way (SHAP)")
    if expl:
        st.pyplot(waterfall_figure(expl), clear_figure=True)
        st.caption(f"Method: {expl['explanation_method']} · units: {expl['contribution_units']}. "
                   "Attributions describe the model, not causes.")
with right:
    st.subheader("OpsMind summary")
    if expl:
        with st.spinner("Writing summary…"):
            res = explain_order(expl, LLMClient.from_env())
        st.markdown(f"**{res['summary']}**")
        st.markdown("**Key model factors**\n" + "\n".join(f"- {k}" for k in res["key_factors"]))
        st.markdown("**Suggested checks**\n" + "\n".join(f"- {a}" for a in res["recommended_actions"]))
        st.caption(res["caveat"])
        st.caption(f"Source: {res['source']}")

feats = load_features()
if row.order_id in feats.index:
    f = feats.loc[row.order_id]
    with st.expander("Order attributes used by the model"):
        st.dataframe(pd.DataFrame({"feature": [config.FEATURE_LABELS[c] for c in config.FEATURES],
                                   "value": [format_value(c, f[c]) for c in config.FEATURES]}),
                     hide_index=True, height=420)

    # ---- optional what-if panel (hypothetical) ----
    with st.expander("What-if scenario (hypothetical)"):
        st.warning("Hypothetical scenario: changes attributes of a past order to see how the MODEL SCORE responds. "
                   "It is not a prediction about any real shipment.", icon=":material/science:")
        pipeline, _ = load_model()
        x = feats.loc[[row.order_id], config.FEATURES].copy()
        def _v(col, lo, hi, default):
            v = pd.to_numeric(x[col].iloc[0], errors="coerce")
            return float(min(max(v, lo), hi)) if pd.notna(v) else default
        w1, w2, w3 = st.columns(3)
        x["distance_km"] = w1.slider("Distance (km)", 0.0, 4000.0, _v("distance_km", 0.0, 4000.0, 500.0), 50.0)
        x["days_remaining_at_approval"] = w2.slider("Days left in promise at approval", 0.0, 60.0,
                                                    _v("days_remaining_at_approval", 0.0, 60.0, 18.0), 0.5)
        x["approval_delay_hours"] = w3.slider("Approval delay (h)", 0.0, 400.0, _v("approval_delay_hours", 0.0, 400.0, 1.0), 1.0)
        w4, w5, _ = st.columns(3)
        x["seller_hist_handling_days"] = w4.slider("Seller historical dispatch time (days)", 0.0, 60.0,
                                                   _v("seller_hist_handling_days", 0.0, 60.0, 4.0), 0.5)
        x["seller_hist_late_rate"] = w5.slider("Seller historical late rate", 0.0, 1.0,
                                               _v("seller_hist_late_rate", 0.0, 1.0, 0.08), 0.01)
        p_new = float(pipeline.predict_proba(x)[0, 1])
        st.metric("Hypothetical model score", f"{p_new:.1%}", delta=f"{100 * (p_new - row.late_probability):+.1f} pp",
                  delta_color="inverse")
