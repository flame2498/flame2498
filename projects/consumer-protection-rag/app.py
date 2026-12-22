"""Document chat with a fully local default and optional Gemini responses."""

import os
from contextlib import closing

import streamlit as st
from dotenv import load_dotenv

from consumer_search import (
    INDEX,
    ROOT,
    answer_text,
    build_index,
    dense_folder,
    generate,
    local_answer,
    open_dense,
    open_index,
    search,
    sources_for_next_turn,
)

st.set_page_config(page_title="Consumer document assistant", layout="centered")
st.title("Consumer document assistant")
st.caption(
    "Search a document collection and ask follow-up questions. The demo contains fictional shop policies."
)
load_dotenv(ROOT / ".env")

if not INDEX.exists():
    st.info(
        "Start with two fictional notices, or run python index.py Data/raw to index your own files locally."
    )
    if st.button("Load demo documents"):
        build_index(ROOT / "examples")
        st.rerun()
    st.stop()

version = INDEX.stat().st_mtime_ns
if st.session_state.get("version") != version:
    st.session_state.update(version=version, messages=[])
with closing(open_index()) as db:
    titles = dict(db.execute("SELECT id, title FROM sources ORDER BY title"))


@st.cache_resource
def vectors(index_version):
    return open_dense()


with st.sidebar:
    st.subheader("Search options")
    selected = st.selectbox(
        "Document", [None, *titles], format_func=lambda k: titles.get(k, "All documents")
    )
    semantic = dense_folder().is_dir() and st.checkbox("Include MiniLM search")
    use_gemini = st.checkbox("Generate answers with Gemini", value=False)
    if use_gemini:
        st.caption(
            "This sends your question, prior topic and matching excerpts or scan images to Google. Use only material you may share."
        )
        if not os.getenv("GEMINI_API_KEY") or not os.getenv("GEMINI_MODEL"):
            st.warning("Set GEMINI_API_KEY and GEMINI_MODEL locally or switch back to local mode.")
            st.stop()
    else:
        st.caption(
            "Local mode returns a matching sentence from the index. No content goes to a model provider."
        )
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

messages = st.session_state.messages
if not messages:
    st.info(
        "Try “When does the returns team acknowledge a damaged item request?” Then ask “Who signed it?”"
    )
for message in messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if question := st.chat_input("Ask about a document"):
    last = next((m for m in reversed(messages) if m.get("focus")), {})
    prior = last.get("question", "")
    sources = last.get("focus", [])
    with st.chat_message("user"):
        st.write(question)
    with (
        closing(open_index()) as db,
        st.chat_message("assistant"),
        st.spinner("Reading documents…"),
    ):
        store = None
        if semantic:
            try:
                _, store = vectors(version)
            except Exception:
                st.caption("The vector index is unavailable. Using keyword search.")
        try:
            pages, direct = search(db, question, prior, sources, selected, store)
        except Exception:
            if store is None:
                raise
            pages, direct = search(db, question, prior, sources, selected)
            st.caption("Vector lookup failed. Using keyword search.")
        if direct:
            answer = direct
        elif not pages:
            answer = "I couldn't find that in the documents. Can you specify a document or phrase?"
        elif use_gemini:
            try:
                answer = generate(db, question, pages, os.environ["GEMINI_API_KEY"], prior)
            except Exception:
                st.warning("Generation failed. Showing a local match instead.")
                answer = local_answer(question, pages)
        else:
            answer = local_answer(question, pages)
        visible = answer_text(answer, len(pages)) or "No answer was available."
        st.write(visible)
        messages.extend(
            [
                {"role": "user", "content": question},
                {
                    "role": "assistant",
                    "content": visible,
                    "question": question,
                    "focus": sources_for_next_turn(answer, pages),
                },
            ]
        )
