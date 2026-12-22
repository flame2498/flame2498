"""Compare local and model-driven tool selection."""

import os

import streamlit as st

from agent import GeminiPlanner, analyze

st.set_page_config(page_title="Transaction explorer", layout="centered")
st.title("Transaction explorer")
st.caption("5,000 sample transactions · Six payment channels · Aggregates only")
use_model = st.toggle("Use Gemini for tool selection", value=False)
if use_model:
    st.info(
        "Your question and the first ranking go to Google. No transaction rows or account identifiers are sent."
    )
    if not all(os.getenv(key) for key in ("GEMINI_MODEL", "GEMINI_API_KEY")):
        st.warning("Set GEMINI_MODEL and GEMINI_API_KEY locally, or turn off Gemini.")
        st.stop()
else:
    st.caption("Local mode uses rules to select a metric and channel. No API key is needed.")
examples = [
    "Which channel had the highest total amount for completed transactions?",
    "Which channel had the highest average completed transaction amount?",
    "Which channel had the most failed transactions?",
]
starter = st.selectbox("Example questions", examples)
with st.form("analysis"):
    question = st.text_input("Question", value=starter, key=starter)
    submit = st.form_submit_button("Analyze", type="primary")
if submit:
    try:
        result = analyze(question, GeminiPlanner() if use_model else None)
    except ValueError:
        st.warning(
            "Ask for a channel ranking by count, total amount or average amount with one optional transaction status."
        )
    except Exception:
        st.error(
            "The analysis could not run. Check the model settings and installed dependencies, or try local mode."
        )
    else:
        st.subheader("Result")
        st.write(result["answer"])
        left, right = st.columns(2)
        with left:
            st.markdown("**Channel ranking**")
            st.dataframe(result["ranking"], hide_index=True)
        with right:
            name = result["trace"][1]["InspectChannel"]["channel"]
            st.markdown(f"**{name} by transaction type**")
            st.dataframe(result["details"], hide_index=True)
        with st.expander("Tool calls"):
            st.json(result["trace"])
st.caption("Amounts are unsigned. Failed and pending amounts describe attempted transactions only.")
