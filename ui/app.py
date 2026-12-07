"""
ui/app.py
---------
Streamlit frontend for the RAG system.

Run with:
    streamlit run ui/app.py

IMPORTANT: The FastAPI server must be running first:
    python run.py server    ← terminal 1
    streamlit run ui/app.py ← terminal 2

The UI calls the FastAPI endpoints — it does NOT import Python modules directly.
This proves your API is a real, working service.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import requests
import json

API_BASE = "http://localhost:8000"

# ── Page config ────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG System",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Production RAG System")
st.caption("Hybrid Retrieval (Chroma + BM25) · Gemini Generation · Feedback Loop")

# ── Sidebar: Ingest documents ──────────────────────────────────
with st.sidebar:
    st.header("📄 Ingest Documents")
    st.caption("Add text documents to the knowledge base")

    doc_id = st.text_input("Document name", placeholder="e.g. rice_blast_notes.txt")
    doc_text = st.text_area("Paste document text here", height=200)

    if st.button("Ingest Document", type="primary"):
        if not doc_text.strip():
            st.error("Please paste some text first.")
        elif not doc_id.strip():
            st.error("Please enter a document name.")
        else:
            with st.spinner("Chunking, embedding, and indexing..."):
                try:
                    r = requests.post(f"{API_BASE}/ingest", json={
                        "text": doc_text,
                        "doc_id": doc_id,
                    })
                    if r.status_code == 200:
                        data = r.json()
                        st.success(f"✓ {data['message']}")
                    else:
                        st.error(f"Error: {r.text}")
                except requests.ConnectionError:
                    st.error("Cannot connect to API server.\nRun: python run.py server")

    st.divider()

    # Feedback stats
    st.header("📊 Feedback Stats")
    if st.button("Refresh Stats"):
        try:
            r = requests.get(f"{API_BASE}/stats")
            if r.status_code == 200:
                stats = r.json()
                st.metric("Total Queries", stats["total_queries"])
                col1, col2 = st.columns(2)
                col1.metric("👍 Positive", stats["positive"])
                col2.metric("👎 Negative", stats["negative"])
                if stats["satisfaction_rate"]:
                    st.metric("Satisfaction", f"{stats['satisfaction_rate']*100:.0f}%")
        except:
            st.warning("Start the server to see stats.")

# ── Main area: Query ───────────────────────────────────────────
st.header("💬 Ask a Question")

col1, col2, col3 = st.columns(3)
top_k = col1.slider("Retrieve top_k chunks", 5, 20, 10)
top_n = col2.slider("Send top_n to Gemini", 2, 8, 4)
use_reranker = col3.toggle("Use reranker", value=True,
    help="Cross-encoder re-scores chunks after retrieval. Slower but more accurate.")

language_label = st.radio("Answer language", ["English", "हिंदी (Hindi)"], horizontal=True)
language = "hi" if language_label.startswith("हिंदी") else "en"

question = st.text_input(
    "Your question",
    placeholder="e.g. How can I control stem borer in rice?"
)

# Session state to remember the last response for feedback
if "last_response" not in st.session_state:
    st.session_state.last_response = None

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Retrieving and generating answer..."):
        try:
            r = requests.post(f"{API_BASE}/query", json={
                "question": question,
                "top_k": top_k,
                "top_n": top_n,
                "use_reranker": use_reranker,
                "language": language,
            })
            if r.status_code == 200:
                st.session_state.last_response = r.json()
            else:
                st.error(f"API error: {r.text}")
        except requests.ConnectionError:
            st.error("Cannot connect to API. Run: python run.py server")

# ── Display response ───────────────────────────────────────────
if st.session_state.last_response:
    resp = st.session_state.last_response

    # Answer
    st.subheader("Answer")
    st.markdown(resp["answer"])
    reranker_badge = "🔁 Reranker ON" if resp.get("reranker_used") else "⚡ Reranker OFF"
    st.caption(f"⏱ Latency: {resp['latency_ms']}ms  ·  {reranker_badge}")
    if resp.get("language") == "hi":
        st.caption(f"Searched in English as: {resp['search_query']}")

    # Feedback buttons
    st.subheader("Was this helpful?")
    fb_col1, fb_col2, _ = st.columns([1, 1, 6])

    if fb_col1.button("👍 Yes"):
        try:
            requests.post(f"{API_BASE}/feedback", json={
                "query_log_id": resp["query_log_id"],
                "query": resp["query"],
                "answer": resp["answer"],
                "is_positive": True,
            })
            st.success("Thanks for your feedback!")
        except: pass

    if fb_col2.button("👎 No"):
        comment = st.text_input("What was wrong? (optional)")
        try:
            requests.post(f"{API_BASE}/feedback", json={
                "query_log_id": resp["query_log_id"],
                "query": resp["query"],
                "answer": resp["answer"],
                "is_positive": False,
                "comment": comment,
            })
            st.warning("Feedback saved. We'll use this to improve!")
        except: pass

    # Retrieved chunks (transparency panel)
    st.divider()
    show_sources = st.toggle("📄 View sources", value=False)

    if show_sources:
        st.caption("These are the document chunks the answer was based on.")
    for i, src in enumerate(resp["sources"] if show_sources else [], 1):
        rerank_label = f" · Rerank={src['rerank_score']:.3f}" if src.get("rerank_score") is not None else ""
        with st.expander(
            f"Chunk {i} · {src['doc_id']} · RRF={src['rrf_score']:.5f}{rerank_label}",
            expanded=(i == 1),
        ):
            score_col1, score_col2, score_col3, score_col4 = st.columns(4)
            score_col1.metric("RRF Score", f"{src['rrf_score']:.5f}",
                help="Combined rank fusion score")
            score_col2.metric("Dense Score",
                f"{src['dense_score']:.4f}" if src['dense_score'] else "—",
                help="Cosine similarity from Chroma")
            score_col3.metric("BM25 Score",
                f"{src['sparse_score']:.4f}" if src['sparse_score'] else "—",
                help="Keyword match score")
            score_col4.metric("Rerank Score",
                f"{src['rerank_score']:.3f}" if src.get('rerank_score') is not None else "—",
                help="Cross-encoder relevance score (higher = more relevant)")

            rank_info = []
            if src['dense_rank']:  rank_info.append(f"Dense rank: #{src['dense_rank']}")
            if src['sparse_rank']: rank_info.append(f"BM25 rank: #{src['sparse_rank']}")
            if rank_info: st.caption(" · ".join(rank_info))

            meta = src.get("metadata", {})
            where = []
            if meta.get("section"):    where.append(f"Section: {meta['section']}")
            if meta.get("page_start"): where.append(f"Page: {meta['page_start']}")
            if meta.get("publisher"):  where.append(f"Publisher: {meta['publisher']}")
            if where: st.caption(" · ".join(where))

            st.markdown(f"**Text:**\n\n{src['text']}")
