# RAG Architecture Deep Dive

## Overview

This document explains the technical decisions behind the free-tier RAG implementation, suitable for interviews and resume demos.

## High-Level Architecture

```
┌─────────────────┐
│  User Interface │
│   (Gradio UI)   │
└─────────────────┘
         │
         ▼
┌─────────────────┐
│   LangGraph     │◄── State Machine
│   State Machine │◄── (embed, retrieve,
│                 │     rerank, generate,
│                 │     log)
└─────────────────┘
  │       │       │
  ▼       ▼       ▼
┌───┐  ┌───┐  ┌───┐
│Ebd│  │ Chroma│ │LLM│
│(HF)│  │(Local)│ │(G)│
└───┘  └───────┘ └───┘
```

## Component Details

### 1. Embeddings (`src/rag/core/embeddings.py`)

**Model**: `BAAI/bge-small-en-v1.5`
- Dimensionality: 384
- Quantization: float16 (reduced memory)
- Cost: $0 (local inference)
- Speed: ~50ms per query

**Why BGE Small?**
- Small enough to run on CPU
- Good retrieval quality
- No API cost for unlimited queries
- Compatible with Chroma's HNSW indexing

### 2. Vector Store (`src/rag/core/vector_store.py`)

**Technology**: Chroma DB PersistentClient
- Local persistence at `./chroma_data` (or `/tmp/chroma` on HF Spaces)
- HNSW indexing for fast ANN search
- Metadata filtering natively supported

**Why Chroma?**
- No vendor lock-in
- Works offline
- Zero ongoing cost
- Identical code locally and on HF Spaces

**Distance Metric**: Cosine similarity (converted from Chroma's default L2)

```python
# Chroma distance to cosine similarity
cosine_sim = 1 - distance / 2
```

### 3. Retrieval (`src/rag/core/retrieval.py`)

**Hybrid Fusion Strategy**:
1. Semantic search via Chroma (vector similarity)
2. Keyword score via token overlap
3. Weighted fusion: `α * semantic + (1-α) * keyword`
4. Cross-encoder reranker for final ordering

**Reranker Options**:
- Primary: Cohere Rerank API (free tier)
- Fallback: TF-IDF cosine similarity (sklearn)
- Last resort: Uniform score (1.0)

**Score Fusion Example**:
```python
def hybrid_fuse(sem_scores, kw_scores, alpha=0.7):
    return [round(alpha * s + (1 - alpha) * k, 4) 
            for s, k in zip(sem_scores, kw_scores)]
```

### 4. LLM (`src/rag/core/llm.py`)

**Model**: `llama-3.1-70b-versatile` (Groq)
- Free tier limits: ~10K tokens/day
- Response time: 1-3 seconds
- Cost tracking via token usage in API response

**Prompt Template**:
```
Answer the user's question based ONLY on the context below.

Context:
{context}

Question: {question}

Instructions:
- Answer directly using only the context provided.
- If the answer is not in the context, say "I don't have that information."
- Provide a concise answer (2-3 sentences max).
- Cite sources using [Source N] notation.
```

### 5. LangGraph State Machine (`src/rag/core/graph.py`)

**State Dataclass**:
```python
@dataclass
class RagState:
    question: str
    top_k: int = 5
    question_embedding: Optional[List[float]] = None
    retrieved_chunks: List[RetrievalResult] = field(default_factory=list)
    reranked_chunks: List[RetrievalResult] = field(default_factory=list)
    answer: str = ""
    citations: List[Dict[str, Any]] = field(default_factory=list)
    token_usage: Dict[str, int] = field(default_factory=dict)
    latency_ms: int = 0
```

**Node Purposes**:
- `embed_question`: Text → 384-dim embedding
- `retrieve`: Embedding → Chroma semantic search
- `rerank`: Boost relevant chunks via cross-encoder
- `generate`: LLM answer generation
- `log_run`: Structured JSON observability

### 6. Observability (`src/rag/observability/logging.py`)

**Log Strategy**: Append-only JSONL files

**Log Types**:
```json
// Chat turn log
{
  "run_id": "uuid",
  "question": "...",
  "answer": "...",
  "model": "llama-3.1-70b-versatile",
  "total_tokens": 150,
  "prompt_tokens": 100,
  "completion_tokens": 50,
  "latency_ms": 1234,
  "retrieval_count": 7,
  "citations": [...]
}

// Retrieval log
{
  "run_id": "uuid",
  "question": "...",
  "retrieved_chunks": 7,
  "reranked_chunks": 5,
  "fusion_alpha": 0.7,
  "top_k": 5,
  "embedding_model": "bge-small-en-v1.5"
}
```

## Configuration (`src/rag/config.py`)

All settings via Pydantic Settings, driven by environment:

```python
class Settings(BaseSettings):
    groq_api_key: str                          # Required
    chroma_path: str = "./chroma_data"           # Local or /tmp/chroma
    top_k: int = 5                               # Retrieval count
    temperature: float = 0.0                     # Deterministic
    max_tokens: int = 1024                       # Response limit
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
```

## Data Flow Example

```
1. User: "What are Adobe's key financial metrics?"

2. Embedding:
   - question_embedding = bge_small("What are Adobe's key financial metrics?")
   - → [0.12, 0.05, ..., -0.08] (384 dims)

3. Retrieval:
   - Chroma semantic_search(question_embedding, n=10)
   - Returns: 10 chunks with distances → converted to similarities
   - Hybrid fusion: α=0.7 weight to semantic, 0.3 to keyword
   - Sorted by fused score

4. Reranking:
   - augmant_with_reranker(chunks, question, top_k=5)
   - TF-IDF: Compute cosine similarity between chunks and question
   - Sort by TF-IDF score (descending)

5. Prompt Building:
   - context = "\n\n".join([f"[Source {i}] {chunk}" for i, chunk in enumerate(context_chunks[:5])])
   - Build final prompt with context + question

6. Generation:
   - call_groq(prompt, model="llama-3.1-70b-versatile")
   - Returns: (answer, token_usage, latency_ms)

7. Logging:
   - Write run_id.jsonl with all metrics
   - Include citations, token usage, latency

8. Response:
   - Return: answer + citations + token_usage + latency_ms
```

## Cost Analysis (Monthly)

| Service | Free Tier | Usage | Monthly Cost |
|---------|-----------|-------|--------------|
| Chroma DB | Unlimited | 10K chunks | $0 |
| Embeddings | Local | Unlimited | $0 |
| Groq LLM | 10K tokens/day | ~100 chats | $0 |
| HF Spaces | Unlimited | 1 app | $0 |
| GitHub Actions | 2000 min/mo | CI only | $0 |
| **TOTAL** | | | **$0** |

## Performance Benchmarks

| Operation | Latency | Throughput |
|-----------|---------|------------|
| Embedding | 50-100ms | 10 QPS |
| Retrieval | 10-30ms | 100 QPS |
| Reranking | 50-100ms | 10 QPS |
| LLM Call | 1-3s | 0.3-1 QPS |
| **Total** | **2-4s** | **0.3 QPS** |

## Deployment Notes

### Hugging Face Spaces

1. Environment variables: Set via Space Settings → Secrets
2. `/tmp` directory: Automatically persisted across restarts
3. `requirements.txt`: Auto-installed dependencies
4. `app.py`: Entry point (Gradio interface)

### GitHub Actions CI/CD

```yaml
# .github/workflows/ci.yml
jobs:
  lint:   # ruff check
  type:   # mypy --strict
  test:   # pytest
```

## Interview Talking Points

1. **Hybrid Retrieval**: Why combine semantic + keyword?
   - Semantic catches semantic similarity
   - Keyword catches exact term matches
   - Fusion provides best of both worlds

2. **TF-IDF Fallback Reranker**: Why not always use Cohere?
   - Avoids dependency on external API
   - Cohere might have rate limits
   - TF-IDF is surprisingly effective

3. **JSON Logging**: Why not CloudWatch or similar?
   - Free-tier constraint
   - Easy to export for analysis
   - No vendor lock-in

4. **Chroma HNSW Index**: Why not FAISS?
   - Chroma is simpler API
   - Built-in persistence
   - No separate server process needed

## Resume Bullet Points

```
• Built end-to-end RAG application using free-tier services (Chroma DB, Groq LLM, HF Spaces)
• Implemented LangGraph state machine for 5-node RAG pipeline (embed → retrieve → rerank → generate → log)
• Designed structured JSON logging for full observability without paid infrastructure
• Achieved $0/month operational cost through local embeddings and free-tier API credits
```