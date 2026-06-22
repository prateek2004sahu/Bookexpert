"""
query.py — RAG query pipeline.

Loads the pre-built ChromaDB, embeds the user's question, retrieves the
top-k most relevant chunks, builds a grounded prompt, and calls Gemini to
produce a cited answer.

This module is imported by both main.py (CLI) and app.py (Streamlit UI).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chromadb
import google.generativeai as genai
from chromadb.utils.embedding_functions import GoogleGenerativeAiEmbeddingFunction
from dotenv import load_dotenv

from src.config import (
    GEMINI_API_KEY,
    GENERATION_MODEL,
    EMBEDDING_MODEL,
    DB_DIR,
    COLLECTION_NAME,
    TOP_K,
)

load_dotenv()

# Configure Gemini once at module import
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are BookExpert, a professional and precise document Q&A assistant. "
    "Your sole source of truth is the CONTEXT INFORMATION provided below. "
    "\n\n"
    "Rules you must follow:\n"
    "1. Answer ONLY using facts present in the context. Never use external knowledge.\n"
    "2. Cite each fact inline using the format (Source: <filename>, Page <n>).\n"
    "3. If the context does not contain enough information to answer the question, "
    "   respond with: 'I am sorry, but the provided documents do not contain the "
    "   answer to your question.'\n"
    "4. Be concise, structured, and professional."
)


# ── Core pipeline ─────────────────────────────────────────────────────────────

def get_collection():
    """Return the ChromaDB collection, raising a clear error if not indexed."""
    if not os.path.exists(DB_DIR) or not os.listdir(DB_DIR):
        raise FileNotFoundError(
            f"Vector database not found at '{DB_DIR}'. "
            "Please run `python -m src.ingest` first."
        )

    client = chromadb.PersistentClient(path=DB_DIR)
    embedding_fn = GoogleGenerativeAiEmbeddingFunction(
        api_key=GEMINI_API_KEY,
        model_name=EMBEDDING_MODEL,
    )

    try:
        return client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_fn,
        )
    except Exception:
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' not found. "
            "Run `python -m src.ingest` to build the database."
        )


def retrieve_context(user_query: str, k: int = TOP_K) -> tuple[list[str], list[dict]]:
    """
    Embed the query and pull the top-k closest chunks from ChromaDB.

    Returns:
        documents: list of raw chunk texts
        metadatas: list of metadata dicts for each chunk
    """
    collection = get_collection()

    results = collection.query(
        query_texts=[user_query],
        n_results=k,
    )

    documents: list[str] = results["documents"][0]
    metadatas: list[dict] = results["metadatas"][0]

    return documents, metadatas


def build_prompt(user_query: str, documents: list[str], metadatas: list[dict]) -> str:
    """Assemble the grounded prompt that is sent to the LLM."""
    context_blocks = []
    for doc, meta in zip(documents, metadatas):
        label = f"Source: {meta['source']}, Page {meta['page']}"
        context_blocks.append(f"[{label}]\n{doc}")

    context_payload = "\n\n---\n\n".join(context_blocks)

    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"CONTEXT INFORMATION:\n{context_payload}\n\n"
        f"USER QUESTION: {user_query}\n\n"
        f"GROUNDED ANSWER:"
    )


def query_rag_pipeline(user_query: str, k: int = TOP_K) -> dict:
    """
    Full RAG pipeline: retrieve → prompt → generate.

    Returns a dict with:
        answer    : str   — LLM-generated grounded answer
        citations : list  — unique "Source: X, Page Y" strings
        chunks    : list  — raw retrieved chunk texts (for inspection)
    """
    if not GEMINI_API_KEY:
        raise EnvironmentError("GEMINI_API_KEY not set. Add it to your .env file.")

    documents, metadatas = retrieve_context(user_query, k=k)

    citations = [
        f"Source: {m['source']}, Page {m['page']}" for m in metadatas
    ]

    prompt = build_prompt(user_query, documents, metadatas)

    model = genai.GenerativeModel(GENERATION_MODEL)
    response = model.generate_content(prompt)

    return {
        "answer": response.text,
        "citations": list(dict.fromkeys(citations)),  # deduplicated, order-preserved
        "chunks": documents,
    }
