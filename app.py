"""
app.py — Streamlit web UI for the BookExpert Document Q&A Bot.

Run with:
    streamlit run app.py
"""

import os
import sys
import time

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.query import query_rag_pipeline
from src.config import TOP_K, DATA_DIR, DB_DIR

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="BookExpert — Document Q&A",
    page_icon="📚",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Lora:ital,wght@0,600;1,400&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Brand header */
    .brand-header {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 1.5rem 0 0.25rem;
    }
    .brand-title {
        font-family: 'Lora', serif;
        font-size: 2rem;
        font-weight: 600;
        color: #1a1a2e;
        margin: 0;
    }
    .brand-sub {
        font-size: 0.9rem;
        color: #64748b;
        margin: 0;
    }

    /* Chat bubbles */
    .user-bubble {
        background: #e8f4fd;
        border-radius: 12px 12px 2px 12px;
        padding: 0.9rem 1.1rem;
        margin: 0.5rem 0;
        max-width: 82%;
        margin-left: auto;
        color: #1a1a2e;
        font-size: 0.95rem;
    }
    .bot-bubble {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 2px 12px 12px 12px;
        padding: 0.9rem 1.1rem;
        margin: 0.5rem 0;
        color: #1a1a2e;
        font-size: 0.95rem;
        line-height: 1.65;
    }
    .citation-block {
        margin-top: 0.75rem;
        padding: 0.6rem 0.85rem;
        background: #f1f5f9;
        border-left: 3px solid #3b82f6;
        border-radius: 0 6px 6px 0;
        font-size: 0.82rem;
        color: #475569;
    }
    .citation-label {
        font-weight: 600;
        color: #3b82f6;
        margin-bottom: 0.3rem;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Status badges */
    .status-ok  { color: #16a34a; font-weight: 600; }
    .status-err { color: #dc2626; font-weight: 600; }

    /* Hide Streamlit branding */
    #MainMenu, footer { visibility: hidden; }
    .stDeployButton { display: none; }
</style>
""", unsafe_allow_html=True)


# ── Header ─────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="brand-header">
    <span style="font-size:2.2rem">📚</span>
    <div>
        <p class="brand-title">BookExpert</p>
        <p class="brand-sub">Ask questions about your uploaded documents — grounded answers, cited sources.</p>
    </div>
</div>
""", unsafe_allow_html=True)

st.divider()

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️  Configuration")

    top_k = st.slider(
        "Chunks to retrieve (k)",
        min_value=1, max_value=8, value=TOP_K,
        help="Higher k → more context but slower & costlier.",
    )

    show_chunks = st.checkbox("Show retrieved chunks", value=False)

    st.divider()
    st.markdown("### 📂  Document Library")

    if os.path.isdir(DATA_DIR):
        files = [f for f in os.listdir(DATA_DIR) if not f.startswith(".")]
        if files:
            for f in sorted(files):
                st.markdown(f"• `{f}`")
        else:
            st.info("No documents found in `./data/`.")
    else:
        st.warning("`./data/` directory missing.")

    st.divider()
    st.markdown("### 🗄️  Vector Database")

    db_ready = os.path.isdir(DB_DIR) and bool(os.listdir(DB_DIR))
    if db_ready:
        st.markdown('<span class="status-ok">● Indexed & ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-err">● Not indexed</span>', unsafe_allow_html=True)
        st.caption("Run `python -m src.ingest` to build the database.")

    st.divider()
    st.caption("BookExpert · RAG with Gemini + ChromaDB")


# ── Session state ─────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.messages.append({
        "role": "assistant",
        "content": (
            "Hello! I'm **BookExpert**, your document Q&A assistant. "
            "Ask me anything about the documents in your library and I'll give you "
            "grounded answers with source citations."
        ),
        "citations": [],
        "chunks": [],
    })


# ── Chat history render ───────────────────────────────────────────────────────

for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="user-bubble">{msg["content"]}</div>', unsafe_allow_html=True)
    else:
        citations_html = ""
        if msg.get("citations"):
            items = "".join(f"<div>📄 {c}</div>" for c in msg["citations"])
            citations_html = (
                f'<div class="citation-block">'
                f'<div class="citation-label">Sources cited</div>'
                f'{items}</div>'
            )

        st.markdown(
            f'<div class="bot-bubble">{msg["content"]}{citations_html}</div>',
            unsafe_allow_html=True,
        )

        if show_chunks and msg.get("chunks"):
            with st.expander("🔍 Retrieved chunks", expanded=False):
                for i, chunk in enumerate(msg["chunks"], 1):
                    st.markdown(f"**Chunk {i}**")
                    st.text(chunk[:600] + ("…" if len(chunk) > 600 else ""))


# ── Input ─────────────────────────────────────────────────────────────────────

user_query = st.chat_input("Ask a question about your documents …")

if user_query:
    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_query,
        "citations": [],
        "chunks": [],
    })
    st.markdown(f'<div class="user-bubble">{user_query}</div>', unsafe_allow_html=True)

    if not db_ready:
        error_msg = (
            "⚠️ The vector database hasn't been built yet. "
            "Please run `python -m src.ingest` from the project root first."
        )
        st.session_state.messages.append({
            "role": "assistant",
            "content": error_msg,
            "citations": [],
            "chunks": [],
        })
        st.markdown(f'<div class="bot-bubble">{error_msg}</div>', unsafe_allow_html=True)
        st.stop()

    with st.spinner("Searching documents and generating answer …"):
        try:
            t0 = time.time()
            result = query_rag_pipeline(user_query, k=top_k)
            elapsed = time.time() - t0

            answer = result["answer"]
            citations = result["citations"]
            chunks = result["chunks"]

            # Render
            citations_html = ""
            if citations:
                items = "".join(f"<div>📄 {c}</div>" for c in citations)
                citations_html = (
                    f'<div class="citation-block">'
                    f'<div class="citation-label">Sources cited</div>'
                    f'{items}</div>'
                )

            st.markdown(
                f'<div class="bot-bubble">{answer}{citations_html}</div>',
                unsafe_allow_html=True,
            )

            if show_chunks and chunks:
                with st.expander("🔍 Retrieved chunks", expanded=False):
                    for i, chunk in enumerate(chunks, 1):
                        st.markdown(f"**Chunk {i}**")
                        st.text(chunk[:600] + ("…" if len(chunk) > 600 else ""))

            st.caption(f"⚡ Answered in {elapsed:.1f}s · {len(citations)} source(s) cited")

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "citations": citations,
                "chunks": chunks,
            })

        except FileNotFoundError as exc:
            err = f"⚠️ {exc}"
            st.markdown(f'<div class="bot-bubble">{err}</div>', unsafe_allow_html=True)
            st.session_state.messages.append({
                "role": "assistant", "content": err, "citations": [], "chunks": [],
            })

        except Exception as exc:
            err = f"❌ An unexpected error occurred: {exc}"
            st.markdown(f'<div class="bot-bubble">{err}</div>', unsafe_allow_html=True)
            st.session_state.messages.append({
                "role": "assistant", "content": err, "citations": [], "chunks": [],
            })
