---
title: RAG Prod
emoji: 📄
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
short_description: Document Q&A with Pinecone, Groq and Gradio
---

# Document Q&A (free tier)

A document RAG app with a deliberately flat codebase: **PyMuPDF + OCR + table extraction + image descriptions → Pinecone → local BGE embeddings → Groq → Gradio**.

No Postgres, no LangGraph, no Docker, no paid vector database.

**Live demo:** https://thrishok-rag-prod.hf.space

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
in Pinecone.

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
├── ingest.py       # CLI: PDF -> Pinecone
├── extract.py      # 5-stage document analysis
├── chunking.py     # text splitter
├── embed.py        # local sentence-transformers embeddings
├── store.py        # small Pinecone wrapper (documents + chat logs)
├── llm.py          # Groq text + vision client
├── rag.py          # retrieval + prompt + answer
├── logs.py         # CLI: show recent Q&A turns
├── config.py       # settings from .env
├── requirements.txt
└── data/
```

Every module is a top-level file. There is no `src/` tree.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# put GROQ_API_KEY and PINECONE_API_KEY in .env
```

## Ingest a document

```bash
python ingest.py data/sample_pdfs/2023-annual-report.pdf
```

Useful flags:

```bash
python ingest.py report.pdf --skip-vision       # skip image descriptions
python ingest.py report.pdf --max-pages 20      # quick test
python ingest.py report.pdf --reset             # wipe the index first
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

## Chat logs

Every answered question is written to Pinecone under the `chat-logs`
namespace — same index, separate namespace, so it never shows up in document
retrieval. Vector ids start with the timestamp, which keeps turns ordered.

```bash
python logs.py        # last 10 turns
python logs.py 50     # last 50
```

This is deliberate: a container's disk is wiped on every restart or rebuild,
so a file-based log would disappear on Hugging Face Spaces. Pinecone keeps the
history and lets you inspect it from any machine with the API key.

## Configuration

All settings live in `.env` and are loaded by `config.py`:

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — | required for answers and image descriptions |
| `GROQ_MODEL_NAME` | `openai/gpt-oss-120b` | text generation |
| `VISION_MODEL_NAME` | `qwen/qwen3.8-27b` | image descriptions |
| `EMBEDDING_MODEL_NAME` | `BAAI/bge-small-en-v1.5` | local embeddings |
| `EMBEDDING_DIM` | `384` | must match the embedding model |
| `PINECONE_API_KEY` | — | required for ingestion and retrieval |
| `PINECONE_INDEX_NAME` | `rag-chunks` | vector index name |
| `EXTRACTED_DIR` | `./extracted_content` | extraction output |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | chunking |
| `TOP_K` | `5` | retrieved chunks per question |
| `ENABLE_OCR` / `ENABLE_TABLES` / `ENABLE_VISION` | `true` | extraction switches |
| `OCR_DPI` | `200` | OCR render resolution |
| `MIN_TEXT_CHARS` | `50` | below this, a page is treated as scanned |

## Vector store: Pinecone

The app stores chunks in a Pinecone serverless index. You only need a key:

```env
PINECONE_API_KEY=pcsk_...
PINECONE_INDEX_NAME=rag-chunks
EMBEDDING_DIM=384
```

The index is created automatically on first use with **384 dimensions,
cosine metric, AWS us-east-1** — the free-tier region. If an index with the
same name already exists at a different dimension, delete it in the Pinecone
console and run the ingest command again.

Pinecone Starter limits: 2 GB storage, 2M write units and 1M read units per
month, 5 indexes, `us-east-1` only. A 787-chunk document uses only a few MB.

## Free-tier stack

| Component | Service | Cost |
|---|---|---|
| PDF extraction | PyMuPDF, pdfplumber, RapidOCR | $0 |
| Embeddings | BAAI/bge-small-en-v1.5 (local) | $0 |
| Vector store | Pinecone Starter | $0 |
| LLM + vision | Groq free tier | $0 |
| UI | Gradio | $0 |

## Deploy to Hugging Face Spaces

1. Push this folder to a Space.
2. Add `GROQ_API_KEY` and `PINECONE_API_KEY` as Space secrets.
3. Ingest the PDF once from your machine (the vectors live in Pinecone, not on the Space).
4. HF Spaces auto-detects `app.py`.

Free Gradio Spaces run on ZeroGPU, which refuses to boot an app without a
`@spaces.GPU` function. `app.py` defines a never-called one for that reason,
and `embed.py` pins the embedding model to CPU because ZeroGPU emulates CUDA.
