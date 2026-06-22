"""
config.py — Centralised configuration and constants for the Document Q&A Bot.
All tuneable parameters live here so you never need to hunt through code.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ──────────────────────────────────────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

# ── Model Names ───────────────────────────────────────────────────────────────
GENERATION_MODEL: str = "gemini-2.5-flash-preview-05-20"
EMBEDDING_MODEL: str = "models/text-embedding-004"

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR: str = os.path.join(BASE_DIR, "data")
DB_DIR: str = os.path.join(BASE_DIR, "db")

# ── ChromaDB ──────────────────────────────────────────────────────────────────
COLLECTION_NAME: str = "document_knowledge_base"

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = 1000        # characters per chunk
CHUNK_OVERLAP: int = 200      # overlap between consecutive chunks

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K: int = 4                # how many chunks to retrieve per query

# ── Supported file extensions ─────────────────────────────────────────────────
SUPPORTED_EXTENSIONS: tuple = (".pdf", ".docx", ".txt")
