# Free-Tier RAG Chat Demo

A production-ready RAG (Retrieval-Augmented Generation) application built entirely on free-tier services. Deployable to Hugging Face Spaces for a live demo link for recruiters.

## 🚀 Live Demo

Deploy to Hugging Face Spaces and share the link on your resume!

## ✨ Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   User Query    │────▶│  Chroma DB      │────▶│  Groq LLM       │
│  (Gradio UI)    │     │  (Local Emb.)   │     │  (Free Tier)    │
└─────────────────┘     └─────────────────┘     └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
    ┌─────────┐            ┌──────────┐           ┌─────────────┐
    │ Gradio  │            │ LangGraph│           │ Structured  │
    │  UI     │◀──────────▶│ State M. │◀─────────▶│  JSON Logs  │
    └─────────┘            └──────────┘           └─────────────┘
```

## 💰 Free Tier Stack

| Component | Service | Cost |
|-----------|---------|------|
| Vector DB | Chroma DB (local) | $0 |
| Embeddings | BAAI/bge-small-en-v1.5 (local) | $0 |
| LLM | Groq (llama-3.1-70b-versatile) | Free tier |
| Hosting | Hugging Face Spaces | $0 |
| CI/CD | GitHub Actions | Free |
| Observability | JSON file logs | $0 |

## 📁 Project Structure

```
rag-production-free/
├── app.py                          # HF Spaces entry point
├── requirements.txt                # HF Spaces dependencies
├── pyproject.toml                  # Project config
├── .env.example                    # Environment template
├── README.md                       # This file
├── ARCHITECTURE.md                 # Detailed design docs
│
├── app/                            # FastAPI backend (optional)
│   └── main.py
│
├── src/
│   ├── rag/                        # Core RAG package
│   │   ├── config.py                 # Pydantic Settings
│   │   ├── __init__.py
│   │   ├── main.py                   # FastAPI app factory
│   │   │
│   │   ├── core/                     # Business logic
│   │   │   ├── __init__.py
│   │   │   ├── embeddings.py         # Local HF embeddings
│   │   │   ├── vector_store.py       # Chroma DB client
│   │   │   ├── retrieval.py          # Hybrid retrieval + reranker
│   │   │   ├── llm.py                # Groq client
│   │   │   └── graph.py              # LangGraph state machine
│   │   │
│   │   ├── observability/
│   │   │   └── logging.py            # Structured JSON logging
│   │   │
│   │   └── utils/
│   │       └── chunking.py           # Text chunking utils
│   │
│   └── ui/                           # Gradio UI
│       └── app.py                    # Chat interface
│
├── scripts/
│   └── ingest_pdf.py                 # CLI: PDF → Chroma
│
├── data/
│   └── sample_pdfs/                  # Demo documents
│
└── requirements/
    ├── base.txt
    ├── api.txt
    ├── ui.txt
    └── dev.txt
```

## 🛠️ Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY (get from https://console.groq.com/keys)
```

### 3. Ingest Documents

```bash
python scripts/ingest_pdf.py data/sample_pdfs/sample.pdf
```

### 4. Run Locally

```bash
# Start the Gradio UI
python -m src.ui.app

# Or use uvicorn for API
uvicorn src.rag.main:app --host 0.0.0.0 --port 8080
```

### 5. Deploy to Hugging Face Spaces

1. Fork this repo to Hugging Face
2. Add `GROQ_API_KEY` to Space Secrets (Settings → Secrets)
3. Set `CHROMA_PATH=/tmp/chroma` (HF Spaces has persistent /tmp)
4. The `app.py` file is auto-detected by HF Spaces

## 📊 Resume-Worthy Features

- **LangGraph State Machine**: 5-node pipeline (embed → retrieve → rerank → generate → log)
- **Hybrid Retrieval**: Semantic (vector) + keyword fusion for better recall
- **Structured JSON Logging**: Full observability without paid services
- **CI/CD**: GitHub Actions for lint, test, and type-check
- **Free Tier Optimized**: All services have $0 ongoing cost

## 🎯 Usage

```python
# Direct API call
from src.rag.core.graph import run_rag

result = run_rag("What is the capital of France?")
print(result.answer)
print(result.citations)
```

## 📈 Metrics Dashboard

View logs in `/app/logs/` or `/logs/`:

- `run_id.jsonl` - One file per chat turn
- Each line is a structured JSON log entry
- Contains: question, answer, token_usage, latency_ms, citations

## 🔄 Future Enhancements

- [ ] Multi-modal RAG (images, tables)
- [ ] Conversation history persistence
- [ ] Evaluation metrics (RAGAS)
- [ ] Custom embedding models

## 📄 License

MIT - Free to use and modify