"""OpsMind AI — Streamlit entry point.

    streamlit run app/dashboard.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402  # type: ignore[reportMissingImports]

st.set_page_config(page_title="OpsMind AI", page_icon=":material/local_shipping:", layout="wide")

pages = [
    st.Page("pages/overview.py", title="Operations Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/order_analysis.py", title="Order Analysis", icon=":material/search:"),
    st.Page("pages/model_performance.py", title="Model Performance", icon=":material/monitoring:"),
    st.Page("pages/ai_assistant.py", title="AI Assistant", icon=":material/smart_toy:"),
]
with st.sidebar:
    st.markdown("### OpsMind AI")
    st.caption("Explainable delivery-risk prediction · Olist marketplace data (2016–2018)")
st.navigation(pages).run()