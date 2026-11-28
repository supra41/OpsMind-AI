import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.common import DISCLAIMER, load_card, load_predictions, require_store, synthetic_banner  # noqa: E402

require_store()
st.title("Operations Overview")
st.caption(DISCLAIMER)
synthetic_banner()

preds = load_predictions()
card = load_card()

# ---- filters (one row) ----
c1, c2, c3 = st.columns([1, 2, 1])
period = c1.selectbox("Period", ["test", "valid", "train"], index=0,
                      format_func=lambda s: {"test": "Test (held-out)", "valid": "Validation", "train": "Train (in-sample)"}[s])
states = c2.multiselect("Customer states", sorted(preds.customer_state.dropna().unique()), placeholder="All states")
risk_filter = c3.multiselect("Risk category", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
if period == "train":
    st.warning("Train-period scores are in-sample and look better than real performance.", icon=":material/warning:")

d = preds[preds.split == period]
if states:
    d = d[d.customer_state.isin(states)]
d = d[d.risk_category.isin(risk_filter)]
if d.empty:
    st.info("No orders match these filters.")
    st.stop()

# ---- KPIs ----
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Eligible orders (all periods)", f"{len(preds):,}")
k2.metric("Orders in view", f"{len(d):,}")
k3.metric("Observed late rate", f"{d.is_late.mean():.1%}", help="Historical outcome — used for evaluation only")
k4.metric("Mean predicted risk", f"{d.late_probability.mean():.1%}")
k5.metric("High-risk queue", f"{(d.risk_category == 'High').sum():,}",
          help=f"Orders above the capacity threshold {card['thresholds']['capacity']:.3f} (top 10% on validation)")

left, right = st.columns(2)
with left:
    st.subheader("Predicted risk distribution")
    bins = np.linspace(0, 1, 21)
    hist = pd.cut(d.late_probability, bins=bins, include_lowest=True).value_counts().sort_index()
    st.bar_chart(pd.DataFrame({"orders": hist.values}, index=[f"{b.left:.2f}–{b.right:.2f}" for b in hist.index]),
                 x_label="Predicted late probability", y_label="Orders", color="#257de0")
with right:
    st.subheader("Observed vs predicted late rate by month")
    m = d.assign(month=d.approved_ts.dt.to_period("M").dt.to_timestamp()).groupby("month").agg(
        observed=("is_late", "mean"), predicted=("late_probability", "mean"))
    st.line_chart(m * 100, y_label="%", color=["#257de0", "#f47230"])

st.subheader("Regional breakdown")
reg = d.groupby("customer_state").agg(orders=("order_id", "size"), observed_late_rate=("is_late", "mean"),
                                      mean_predicted=("late_probability", "mean"),
                                      high_risk=("risk_category", lambda s: (s == "High").sum())).sort_values("orders", ascending=False)
st.dataframe(reg, column_config={
    "observed_late_rate": st.column_config.ProgressColumn("Observed late rate", format="%.3f", min_value=0, max_value=max(0.3, reg.observed_late_rate.max())),
    "mean_predicted": st.column_config.ProgressColumn("Mean predicted", format="%.3f", min_value=0, max_value=max(0.3, reg.mean_predicted.max())),
})

st.subheader("High-risk review queue")
q = d[d.risk_category == "High"].sort_values("late_probability", ascending=False)
st.caption(f"{len(q):,} orders above the threshold, highest risk first. Open one on **Order Analysis** for its explanation.")
cols = ["order_id", "approved_ts", "customer_state", "seller_state", "product_category", "total_price",
        "distance_km", "late_probability", "is_late"]
st.dataframe(q[cols].head(200), hide_index=True, column_config={
    "late_probability": st.column_config.ProgressColumn("p(late)", format="%.3f", min_value=0, max_value=1),
    "is_late": st.column_config.CheckboxColumn("Was late (historical)"),
    "distance_km": st.column_config.NumberColumn("Distance km", format="%.0f"),
    "total_price": st.column_config.NumberColumn("Value R$", format="%.2f"),
})
st.download_button("Download queue (CSV)", q[cols].to_csv(index=False).encode(), "high_risk_queue.csv", "text/csv")
