# Document Q&A (free tier)

A document RAG app with a deliberately flat codebase: **PyMuPDF + OCR + table extraction + image descriptions → Chroma → local BGE embeddings → Groq → Gradio**.

No Postgres, no LangGraph, no Docker, no paid vector database.

## How extraction works

`extract.py` analyzes each PDF in five stages, then `ingest.py` chunks, embeds and stores it.

| Stage | Tool | What it does |
|---|---|---|
| 1 | PyMuPDF | Pulls selectable text and embedded images per page |
| 2 | RapidOCR | Runs OCR **only** on pages with no selectable text |
| 3 | pdfplumber | Detects tables and converts them to Markdown |
| 4 | Groq vision (`qwen/qwen3.8-27b`) | Writes a description of each extracted image |
| 5 | — | Merges text + tables + image descriptions into one JSON/Markdown file |

The merged page text is then split with `RecursiveCharacterTextSplitter`
(1000 chars, 200 overlap), embedded with `BAAI/bge-small-en-v1.5`, and stored
in Chroma.

Extraction output is written to `extracted_content/`:

```
extracted_content/
├── <document>.json      # structured pages (text, tables, images, descriptions)
├── <document>.md        # human-readable version
└── images/<document>/   # extracted image files
```

## Flat project layout

```
rag-production-free/
├── app.py          # Gradio UI (entry point)
├── ingest.py       # CLI: PDF -> Chroma
├── extract.py      # 5-stage document analysis
├── chunk.py        # text splitter
├── embed.py        # local sentence-transformers embeddings
├── store.py        # Chroma wrapper
├── llm.py          # Groq text + vision client
├── rag.py          # retrieval + prompt + answer
├── config.py       # settings from .env
├── requirements.txt
└── data/
```

Every module is a top-level file. There is no `src/` tree.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# put your GROQ_API_KEY in .env
```

## Ingest a document

```bash
python ingest.py data/sample_pdfs/2023-annual-report.pdf
```

Useful flags:

```bash
python ingest.py report.pdf --skip-vision       # skip image descriptions
python ingest.py report.pdf --max-pages 20      # quick test
python ingest.py report.pdf --reset             # wipe the collection first
python ingest.py report.pdf --append            # keep old chunks too (default replaces)
python ingest.py report.pdf --skip-ocr --skip-tables
```

You can also run extraction alone:

```bash
python extract.py report.pdf --max-pages 5
```

## Run the app

```bash
python app.py
```

Open **http://127.0.0.1:7860** (or http://localhost:7860), ask a question, and
expand **Retrieval details** to inspect the retrieved chunks, pages, similarity
scores, tokens and latency.

> `0.0.0.0` is a bind address, not a browser URL. For Hugging Face Spaces or
> Docker, set `GRADIO_SERVER_NAME=0.0.0.0` and open the forwarded port.

## Configuration

All settings live in `.env` and are loaded by `config.py`:

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — | required for answers and image descriptions |
| `GROQ_MODEL_NAME` | `openai/gpt-oss-120b` | text generation |
| `VISION_MODEL_NAME` | `qwen/qwen3.8-27b` | image descriptions |
| `EMBEDDING_MODEL_NAME` | `BAAI/bge-small-en-v1.5` | local embeddings |
| `CHROMA_PATH` | `./chroma_data` | vector store |
| `EXTRACTED_DIR` | `./extracted_content` | extraction output |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | chunking |
| `TOP_K` | `5` | retrieved chunks per question |
| `ENABLE_OCR` / `ENABLE_TABLES` / `ENABLE_VISION` | `true` | extraction switches |
| `OCR_DPI` | `200` | OCR render resolution |
| `MIN_TEXT_CHARS` | `50` | below this, a page is treated as scanned |

## Free-tier stack

| Component | Service | Cost |
|---|---|---|
| PDF extraction | PyMuPDF, pdfplumber, RapidOCR | $0 |
| Embeddings | BAAI/bge-small-en-v1.5 (local) | $0 |
| Vector store | Chroma (local, persistent) | $0 |
| LLM + vision | Groq free tier | $0 |
| UI | Gradio | $0 |

## Deploy to Hugging Face Spaces

1. Push this folder to a Space.
2. Add `GROQ_API_KEY` as a Space secret.
3. Set `CHROMA_PATH=/tmp/chroma` (Spaces only persist `/tmp`).
4. Ingest the PDF at build/startup, or commit a pre-built `chroma_data/` (not recommended for large files).
5. HF Spaces auto-detects `app.py`.
