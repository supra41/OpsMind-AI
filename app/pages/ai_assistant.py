import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from app.common import explain, require_store, synthetic_banner  # noqa: E402
from src.llm_assistant import LLMClient, OpsAssistant, OpsStore  # noqa: E402

require_store()
st.title("AI Assistant")
st.caption("Answers are built from stored model outputs. The LLM only words the evidence — it never changes a "
           "prediction — and falls back to rule-based answers when no LLM is configured.")
synthetic_banner()

client = LLMClient.from_env()
with st.sidebar:
    st.markdown("**LLM status**")
    if client.available:
        st.success(f"Connected: {client.label}", icon=":material/check_circle:")
    else:
        st.warning("No LLM key — using rule-based fallback. Set OPSMIND_LLM_PROVIDER and an API key in .env.",
                   icon=":material/key_off:")


@st.cache_resource(show_spinner=False)
def assistant() -> OpsAssistant:
    return OpsAssistant(OpsStore(), LLMClient.from_env(), live_explainer=explain)


bot = assistant()
if "chat" not in st.session_state:
    st.session_state.chat = []

examples = ["Which orders have the highest predicted risk?", "Summarize the high-risk review queue.",
            "Which factors contribute most to predictions?", "How accurate is the model?"]
cols = st.columns(len(examples))
clicked = next((q for c, q in zip(cols, examples) if c.button(q)), None)
if st.session_state.get("order_id"):
    if st.button(f"Why is order {st.session_state.order_id[:10]}… scored this way?"):
        clicked = f"Why is order {st.session_state.order_id} classified this way?"

for msg in st.session_state.chat:
    with st.chat_message(msg["role"]):
        st.markdown(msg["text"])
        if msg.get("table") is not None:
            st.dataframe(msg["table"], hide_index=True)

question = st.chat_input("Ask about an order ID, the risk queue, model factors or performance…") or clicked
if question:
    st.session_state.chat.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving model evidence…"):
            ans = bot.ask(question)
        st.markdown(ans.text)
        if ans.table is not None:
            st.dataframe(ans.table, hide_index=True)
        st.caption(f"Source: {ans.source}")
    st.session_state.chat.append({"role": "assistant", "text": ans.text, "table": ans.table})
