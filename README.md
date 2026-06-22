# 📚 BookExpert — Document Q&A Bot with RAG

A production-ready **Retrieval-Augmented Generation (RAG)** system that lets you ask natural-language questions about your own documents (PDF, DOCX, TXT) and receive grounded, cited answers powered by **Google Gemini** and **ChromaDB**.

---

## 🏗️ Architecture

```
                         ┌──────────────────────┐
                         │  Your Documents      │
                         │  (PDF / DOCX / TXT)  │
                         └──────────┬───────────┘
                                    │  ingest.py
                                    ▼
┌────────────┐          ┌──────────────────────┐          ┌────────────────┐
│ User Query │─────────▶│  ChromaDB (local)    │─────────▶│ Top-k Chunks   │
└─────┬──────┘          │  text-embedding-004  │          └──────┬─────────┘
      │                 └──────────────────────┘                 │
      │                                                          ▼
      │                 ┌──────────────────────┐          ┌──────────────────┐
      └────────────────▶│  Prompt Formulator   │◀─────────│  Source Citations│
                        └──────────┬───────────┘          └──────────────────┘
                                   │
                                   ▼
                        ┌──────────────────────┐
                        │  Gemini 2.5 Flash    │
                        └──────────┬───────────┘
                                   │
                                   ▼
                        ┌──────────────────────┐
                        │  Grounded Answer +   │
                        │  Inline Citations    │
                        └──────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- A [Google Gemini API Key](https://aistudio.google.com/apikey)

### 1. Clone & Set Up Environment

```bash
git clone <your-repo-url>
cd document-qa-bot

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure API Key

```bash
cp .env.example .env
# Edit .env and add your key:
# GEMINI_API_KEY=your_actual_key_here
```

### 3. Add Your Documents

Place your `.pdf`, `.docx`, or `.txt` files into the `./data/` directory.

Four sample documents are already included:
| File | Description |
|------|-------------|
| `business_report.pdf` | Nexus Corp FY2025 Annual Report |
| `science_paper.pdf` | Neural Plasticity Review Paper |
| `factsheet.docx` | NexusAI Platform v4.0 Product Factsheet |
| `faq.txt` | BookExpert System FAQ |

### 4. Index Documents (run once)

```bash
python -m src.ingest
```

This reads all documents, chunks them, generates embeddings via Gemini, and saves a persistent ChromaDB vector store to `./db/`.

### 5. Ask Questions

**Option A — Streamlit Web UI (recommended):**
```bash
streamlit run app.py
```
Open http://localhost:8501 in your browser.

**Option B — Interactive CLI:**
```bash
python -m src.main
```

---

## 📁 Project Structure

```
document-qa-bot/
├── .env.example          # Template for API key configuration
├── .gitignore            # Excludes venv, .env, db/ from git
├── README.md             # This file
├── requirements.txt      # Pinned dependencies
├── app.py                # Streamlit web UI
├── data/                 # Source documents (PDF, DOCX, TXT)
│   ├── business_report.pdf
│   ├── science_paper.pdf
│   ├── factsheet.docx
│   └── faq.txt
├── db/                   # ChromaDB vector store (auto-generated, gitignored)
└── src/
    ├── __init__.py
    ├── config.py         # All constants & tunable parameters
    ├── ingest.py         # Ingestion pipeline: extract → chunk → embed → store
    ├── query.py          # Query pipeline: retrieve → prompt → generate
    └── main.py           # Interactive CLI interface
```

---

## ⚙️ Configuration

All tunable parameters are in `src/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `GENERATION_MODEL` | `gemini-2.5-flash-preview-05-20` | Gemini model for text generation |
| `EMBEDDING_MODEL` | `models/text-embedding-004` | Gemini model for embeddings |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks |
| `TOP_K` | `4` | Number of chunks retrieved per query |

---

## 🧠 How RAG Works (Technical Details)

### Ingestion Pipeline (`ingest.py`)

1. **Document Extraction** — `pypdf` extracts page-level text from PDFs; `python-docx` processes Word files paragraph-by-paragraph; plain text files are read directly. Each page/section is stored as `{"text": "...", "metadata": {"source": "file.pdf", "page": 3}}`.

2. **Recursive Chunking** — Text is split into overlapping windows. The splitter tries to break at natural boundaries (`\n\n` → `\n` → ` `) to preserve semantic coherence.

3. **Embedding & Storage** — Each chunk is embedded via `text-embedding-004` (768-dim vectors) and stored in a `PersistentClient` ChromaDB using cosine similarity space. Embeddings are computed in batches of 100 to stay within API rate limits.

### Query Pipeline (`query.py`)

1. **Query Embedding** — The user's question is embedded using the same `text-embedding-004` model.

2. **Similarity Search** — ChromaDB performs an approximate nearest-neighbour search (HNSW algorithm) to find the top-k most semantically similar chunks.

3. **Prompt Construction** — Retrieved chunks are formatted with their source citations and injected into a strict grounding prompt that instructs Gemini to answer **only** from the provided context.

4. **Generation** — `gemini-2.5-flash-preview-05-20` generates the final answer with inline citations.

### Hallucination Prevention

The system prompt explicitly instructs the model:
> *"Answer ONLY using facts present in the context. Never use external knowledge. If the context does not contain the answer, say so."*

---

## 🛡️ Preventing Common Pitfalls

| Pitfall | Our Solution |
|---------|-------------|
| Model hallucination | Strict grounding system prompt |
| Lost context at chunk boundaries | 200-char chunk overlap |
| Slow re-ingestion | One-time indexing, disk-persisted ChromaDB |
| Sensitive API keys exposed | `.env` file, excluded from git |
| Irrelevant chunks polluting context | Cosine similarity + top-k filtering |

---

## 📝 Example Questions

Once indexed, try asking:

- *"What was Nexus Corp's revenue in FY2025?"*
- *"What are the pricing tiers for NexusAI?"*
- *"Explain the role of BDNF in synaptic plasticity."*
- *"What security certifications does NexusAI hold?"*
- *"What is chunk overlap and why does it matter?"*

---

## 🔧 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `google-generativeai` | ≥0.3.0 | Gemini LLM + embeddings |
| `chromadb` | ≥0.4.22 | Local vector database |
| `pypdf` | ≥4.0.0 | PDF text extraction |
| `python-docx` | ≥1.1.0 | DOCX text extraction |
| `python-dotenv` | ≥1.0.1 | `.env` file management |
| `streamlit` | ≥1.30.0 | Web UI |
| `tqdm` | ≥4.66.0 | Progress bars |

---

## 📄 License

MIT — free to use, modify, and distribute.
# Bookexpert
