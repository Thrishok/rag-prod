"""Chat API endpoint — the main RAG orchestrator.

POST /chat
GET /chat/{run_id}

Request: { "question": "What is this document about?" }
Response: { "answer": "...", "citations": [...], "token_usage": {...}, "latency_ms": 123, "run_id": "uuid" }
"""

from __future__ import annotations

import uuid
import logging
import time
from typing import Dict, Any, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ...config import settings
from ...core.embeddings import get_embedding
from ...core.vector_store import ChromaVectorStore
from ...core.retrieval import (
    augment_with_reranker,
    RetrievalResult,
    simple_keyword_match_score,
    convert_distance_to_similarity,
)
from ...core.llm import call_llm
from ...observability.logging import (
    log_chat_turn,
    log_retrieval_metrics,
    log_api_call,
)

router = APIRouter()
logger = logging.getLogger(__name__)

# Chroma store (singleton, initialized lazily)
_vector_store: Optional[ChromaVectorStore] = None


def get_vector_store() -> ChromaVectorStore:
    """Get or create the Chroma vector store singleton."""
    global _vector_store
    if _vector_store is None:
        _vector_store = ChromaVectorStore(persist_path=settings.chroma_path)
    return _vector_store


# ------------------------------------------------------------------
# Request / Response models
# ------------------------------------------------------------------

class ChatRequest(BaseModel):
    """Incoming chat request."""

    question: str = Field(..., min_length=1, max_length=2000, description="User's question")
    top_k: int = Field(default=settings.top_k, ge=1, le=20, description="Number of retrieved chunks")


class ChatResponse(BaseModel):
    """Outgoing chat response."""

    answer: str = Field(..., description="LLM-generated answer")
    citations: List[Dict[str, Any]] = Field(default_factory=list, description="Source citations")
    token_usage: Dict[str, int] = Field(default_factory=dict, description="Prompt/completion tokens")
    latency_ms: int = Field(..., description="Total round-trip latency in milliseconds")
    run_id: str = Field(..., description="Unique run identifier")
    retrieval_count: int = Field(default=0, description="Number of chunks retrieved")


# ------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------


def chroma_query_to_results(
    query_result: Dict[str, Any],
    query_text: str,
) -> List[RetrievalResult]:
    """Convert raw Chroma query output to list of RetrievalResult objects."""

    ids = query_result.get("ids", [[]])[0] or []
    docs = query_result.get("documents", [[]])[0] or []
    metas = query_result.get("metadatas", [[]])[0] or []
    dists = query_result.get("distances", [[]])[0] or []

    results = []
    for i in range(len(ids)):
        chunk_id = str(ids[i])
        doc = docs[i] if i < len(docs) else ""
        meta = metas[i] if i < len(metas) else {}
        dist = dists[i] if i < len(dists) else 2.0

        semantic_score = convert_distance_to_similarity(dist)
        keyword_score = simple_keyword_match_score(query_text, doc)

        results.append(
            RetrievalResult(
                chunk_id=chunk_id,
                document=doc,
                metadata=meta,
                semantic_score=semantic_score,
                keyword_score=keyword_score,
            )
        )

    return results


# ------------------------------------------------------------------
# Chat endpoint
# ------------------------------------------------------------------


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest) -> ChatResponse:
    """Main chat endpoint: embed → retrieve → rerank → generate → log."""

    start_time = time.time()
    run_id = str(uuid.uuid4())

    # --- 1. Embed the question ---
    try:
        question_embedding = get_embedding(request.question)
    except Exception as e:
        logger.exception("Embedding failed")
        raise HTTPException(status_code=500, detail=f"Embedding error: {str(e)}")

    # --- 2. Retrieve from Chroma (semantic + keyword hybrid) ---
    try:
        store = get_vector_store()

        # Semantic search
        sem_results = store.semantic_search(
            query_embedding=question_embedding,
            n_results=request.top_k,
            where=None,
        )

        # Convert to RetrievalResult objects with scores
        results = chroma_query_to_results(sem_results, request.question)

        # Add keyword-style filtering via metadata
        # For demo: filter out chunks with tables (or adjust as needed)
        filtered = [r for r in results if r.metadata.get("has_tables", None) is not True]

        # Hybrid fusion
        alpha = 0.7  # Weight for semantic vs keyword
        for r in filtered:
            fused = alpha * r.semantic_score + (1 - alpha) * r.keyword_score
            r.keyword_score = fused  # Store fused score in keyword_score field temporarily

        # Sort by fused score (now in keyword_score)
        filtered.sort(key=lambda x: x.keyword_score, reverse=True)

        # --- 3. Rerank with cross-encoder or TF-IDF fallback ---
        reranked = augment_with_reranker(
            filtered,
            request.question,
            top_k=settings.top_k,
        )

    except Exception as e:
        logger.exception("Retrieval failed")
        raise HTTPException(status_code=500, detail=f"Retrieval error: {str(e)}")

    # --- 4. Build context and prompt ---
    context_chunks = reranked[:5]
    context_parts = []
    citations = []

    for i, r in enumerate(context_chunks, start=1):
        text = r.document[:1000]
        context_parts.append(f"[Source {i}] {text}")

        citations.append(
            {
                "source": f"chunk_{i}",
                "text": text[:200] + ("..." if len(text) > 200 else ""),
                "metadata": r.metadata,
            }
        )

    context = "\n\n".join(context_parts)

    prompt = f"""Answer the user's question based ONLY on the context below.

Context:
{context}

Question: {request.question}

Instructions:
- Answer directly using only the context provided.
- If the answer is not in the context, say "I don't have that information in the provided documents."
- Provide a concise answer (2-3 sentences max).
- Cite sources using [Source N] notation.

Answer:"""

    # --- 5. Call Groq LLM ---
    try:
        answer, token_usage, latency_ms = call_llm(
            prompt=prompt,
            model=settings.groq_model_name,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
        )
    except Exception as e:
        logger.exception("LLM generation failed")
        raise HTTPException(status_code=500, detail=f"LLM error: {str(e)}")

    total_latency = int((time.time() - start_time) * 1000)

    # --- 6. Structured logging ---
    log_chat_turn(
        run_id=run_id,
        session_id="",
        question=request.question,
        answer=answer,
        model=settings.groq_model_name,
        total_tokens=sum(token_usage.values()) if token_usage else 0,
        prompt_tokens=token_usage.get("prompt", 0),
        completion_tokens=token_usage.get("completion", 0),
        latency_ms=total_latency,
        retrieval_count=len(reranked),
        cost_usd=None,
        extra={"citations": citations},
    )

    log_retrieval_metrics(
        run_id=run_id,
        session_id="",
        question=request.question,
        retrieved_chunks=len(reranked),
        reranked_chunks=len(reranked),
        fusion_alpha=0.7,
        top_k=settings.top_k,
        embedding_model=settings.embedding_model_name,
        timestamp=None,
    )

    if token_usage:
        log_api_call(
            run_id=run_id,
            session_id="",
            service="groq",
            model=settings.groq_model_name,
            endpoint="/chat/completions",
            tokens_used=sum(token_usage.values()),
            latency_ms=total_latency,
            cost_usd=None,
        )

    return ChatResponse(
        answer=answer,
        citations=citations,
        token_usage=token_usage,
        latency_ms=total_latency,
        run_id=run_id,
        retrieval_count=len(reranked),
    )


# ------------------------------------------------------------------
# Get run history (optional endpoint for debugging)
# ------------------------------------------------------------------


@router.get("/chat/{run_id}", response_model=Optional[Dict[str, Any]])
async def get_chat_run(run_id: str) -> Optional[Dict[str, Any]]:
    """Get a specific run by ID (for debugging / audit trail)."""
    import json
    import os

    log_path = os.path.join(settings.log_dir or "/app/logs", f"{run_id}.jsonl")
    if os.path.exists(log_path):
        entries = []
        with open(log_path, "r") as f:
            for line in f:
                try:
                    entries.append(json.loads(line.strip()))
                except json.JSONDecodeError:
                    continue
        return {"run_id": run_id, "logs": entries}
    return None