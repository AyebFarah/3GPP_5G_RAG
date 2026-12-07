"""Demo chat UI: ask a question, see the answer, its citations and the retrieved sources.

Run from the project root:  streamlit run src/app/app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # make `src` importable

import streamlit as st

from src.rag import config
from src.rag.generation import answer
from src.rag.retrieval import retrieve

st.set_page_config(page_title="3GPP 5G RAG", layout="wide")
st.title("3GPP 5G assistant (TS 23.501 / TS 24.501, Rel-18)")
st.caption("Answers come only from the two specifications and cite their sources. "
           "Responses take about 20-60 s on CPU.")

with st.sidebar:
    st.header("Retrieval options")
    hybrid = st.checkbox("Hybrid (vector + BM25)", True)
    rerank = st.checkbox("Reranker", True)
    routing = st.checkbox("Query routing", True)
    k = st.slider("Passages given to the LLM (k)", 1, 10, config.TOP_K)
    st.markdown(f"**LLM:** `{config.LLM_MODEL}`")

question = st.text_input("Your question", placeholder="What does cause #9 mean in 5GMM?")

if st.button("Ask") and question.strip():
    with st.spinner("Retrieving and generating..."):
        chunks = retrieve(question, k, hybrid=hybrid, rerank=rerank, routing=routing)
        result = answer(question, chunks,
                        run_config={"hybrid": hybrid, "rerank": rerank, "routing": routing, "k": k})

    if result["refused"]:
        st.warning(result["answer"])
    else:
        st.subheader("Answer")
        st.write(result["answer"])
        if result["citations"]:
            st.markdown("**Citations:** " + ", ".join(
                f"`[{c['spec']} §{c['section']}]`" for c in result["citations"]))
        else:
            st.info("The answer contains no valid citation tag.")
        if result["invalid_citations"]:
            st.error("Invalid citations (not in the retrieved passages): "
                     + ", ".join(f"{c['spec']} §{c['section']}" for c in result["invalid_citations"]))

    st.subheader("Retrieved sources")
    for c in chunks:
        title = f"#{c['rank']}  [{c['spec']} §{c['section']}] {c['title']}  (score {c['score']:.3f})"
        with st.expander(title):
            st.caption(" > ".join(c["section_path"]))
            st.text(c["text"])