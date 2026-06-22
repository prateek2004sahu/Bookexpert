"""
ingest.py — Document ingestion pipeline.

Run this script once (or whenever your document library changes) to:
  1. Extract text from all supported files in ./data
  2. Split text into overlapping chunks
  3. Embed each chunk using Gemini text-embedding-004
  4. Persist everything into a local ChromaDB database at ./db

Usage:
    python -m src.ingest
    # or from project root:
    python src/ingest.py
"""

import os
import sys
from tqdm import tqdm

# Allow running directly as a script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chromadb
from chromadb.utils.embedding_functions import GoogleGenerativeAiEmbeddingFunction
from pypdf import PdfReader
from docx import Document

from src.config import (
    GEMINI_API_KEY,
    EMBEDDING_MODEL,
    DATA_DIR,
    DB_DIR,
    COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    SUPPORTED_EXTENSIONS,
)


# ── Extraction helpers ────────────────────────────────────────────────────────

def extract_pdf_pages(file_path: str) -> list[dict]:
    """Extract page-level text from a PDF, keeping source + page metadata."""
    extracted = []
    file_name = os.path.basename(file_path)

    try:
        reader = PdfReader(file_path)
        for idx, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                clean = " ".join(text.split())
                extracted.append({
                    "text": clean,
                    "metadata": {"source": file_name, "page": idx + 1},
                })
    except Exception as exc:
        print(f"  [ERROR] Could not read PDF '{file_name}': {exc}")

    return extracted


def extract_docx_pages(file_path: str) -> list[dict]:
    """
    Extract paragraph-level text from a .docx file.
    DOCX files don't have 'pages' in the raw XML; we group every
    ~20 paragraphs as a logical 'page' so metadata stays useful.
    """
    extracted = []
    file_name = os.path.basename(file_path)
    page_group = 20  # paragraphs per synthetic page

    try:
        doc = Document(file_path)
        paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

        for page_num, start in enumerate(range(0, len(paras), page_group), start=1):
            chunk_paras = paras[start: start + page_group]
            text = " ".join(chunk_paras)
            if text:
                extracted.append({
                    "text": text,
                    "metadata": {"source": file_name, "page": page_num},
                })
    except Exception as exc:
        print(f"  [ERROR] Could not read DOCX '{file_name}': {exc}")

    return extracted


def extract_txt_pages(file_path: str) -> list[dict]:
    """Extract text from a plain .txt file (treated as a single 'page')."""
    file_name = os.path.basename(file_path)

    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
            text = " ".join(fh.read().split())
        if text:
            return [{"text": text, "metadata": {"source": file_name, "page": 1}}]
    except Exception as exc:
        print(f"  [ERROR] Could not read TXT '{file_name}': {exc}")

    return []


def extract_documents(data_dir: str) -> list[dict]:
    """Scan data_dir and extract all supported documents into page dicts."""
    all_pages: list[dict] = []
    files = [
        f for f in os.listdir(data_dir)
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS
    ]

    if not files:
        print(f"[WARNING] No supported documents found in '{data_dir}'.")
        print(f"          Add .pdf, .docx, or .txt files and re-run ingest.")
        return []

    print(f"\n📂  Found {len(files)} document(s) in '{data_dir}':")
    for file_name in files:
        full_path = os.path.join(data_dir, file_name)
        ext = os.path.splitext(file_name)[1].lower()
        print(f"  • {file_name}", end=" … ")

        if ext == ".pdf":
            pages = extract_pdf_pages(full_path)
        elif ext == ".docx":
            pages = extract_docx_pages(full_path)
        elif ext == ".txt":
            pages = extract_txt_pages(full_path)
        else:
            pages = []

        print(f"{len(pages)} page(s) extracted")
        all_pages.extend(pages)

    return all_pages


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_pages(
    pages: list[dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """
    Recursively split page text into overlapping chunks.
    We attempt to split on paragraph breaks, then newlines, then spaces
    to preserve semantic boundaries wherever possible.
    """
    chunks: list[dict] = []

    for page in pages:
        text: str = page["text"]
        metadata: dict = page["metadata"]
        text_length = len(text)
        start = 0

        while start < text_length:
            end = min(start + chunk_size, text_length)
            chunk_text = text[start:end]

            # Try to end at a natural boundary (paragraph > newline > space)
            if end < text_length:
                for sep in ["\n\n", "\n", " "]:
                    boundary = chunk_text.rfind(sep)
                    if boundary != -1 and boundary > chunk_size // 2:
                        end = start + boundary + len(sep)
                        chunk_text = text[start:end]
                        break

            chunks.append({
                "text": chunk_text.strip(),
                "metadata": {
                    "source": metadata["source"],
                    "page": metadata["page"],
                    "chunk_range": f"{start}-{end}",
                },
            })

            start += chunk_size - chunk_overlap

    return chunks


# ── Vector DB ─────────────────────────────────────────────────────────────────

def save_to_vector_db(chunks: list[dict], db_path: str = DB_DIR) -> None:
    """Embed chunks with Gemini and persist them in a local ChromaDB."""
    if not GEMINI_API_KEY:
        print("[ERROR] GEMINI_API_KEY not set. Add it to your .env file.")
        sys.exit(1)

    os.makedirs(db_path, exist_ok=True)

    client = chromadb.PersistentClient(path=db_path)

    embedding_fn = GoogleGenerativeAiEmbeddingFunction(
        api_key=GEMINI_API_KEY,
        model_name=EMBEDDING_MODEL,
    )

    # Delete and recreate collection to ensure a clean re-index
    try:
        client.delete_collection(name=COLLECTION_NAME)
        print("  ♻️  Existing collection removed — rebuilding from scratch.")
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    # Batch upload in groups of 100 to stay within API limits
    batch_size = 100
    total = len(chunks)

    print(f"\n🔢  Embedding & indexing {total} chunk(s) …")
    for batch_start in tqdm(range(0, total, batch_size), unit="batch"):
        batch = chunks[batch_start: batch_start + batch_size]
        collection.add(
            ids=[f"id_{batch_start + i}" for i in range(len(batch))],
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
        )

    print(f"\n✅  Successfully indexed {total} chunks into '{db_path}'.")


# ── Entry point ───────────────────────────────────────────────────────────────

def run_ingestion() -> None:
    print("=" * 60)
    print("  BookExpert — Document Ingestion Pipeline")
    print("=" * 60)

    pages = extract_documents(DATA_DIR)
    if not pages:
        return

    print(f"\n✂️   Chunking {len(pages)} page(s) …")
    chunks = chunk_pages(pages)
    print(f"    → {len(chunks)} chunk(s) produced (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

    save_to_vector_db(chunks)
    print("\n🎉  Ingestion complete. You can now run main.py to ask questions.")


if __name__ == "__main__":
    run_ingestion()
