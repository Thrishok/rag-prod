"""LangGraph state machine for the free-tier RAG pipeline.

State flows: question → embed → retrieve → rerank → generate → log → finish

Each node is isolated and instrumentable (OpenTelemetry, structured logging).
"""

from __future__ import annotations

import uuid
import logging
import time
from typing import Dict, Any, List, Optional

from dataclasses import dataclass, field

from .embeddings import get_embedding
from .vector_store import ChromaVectorStore
from .llm import call_llm
from .retrieval import (
    hybrid_fuse,
    rerank_cross_encoder,
    augment_with_reranker,
    RetrievalResult,
    simple_keyword_match_score,
    convert_distance_to_similarity,
)
from ..observability.logging import (
    log_chat_turn,
    log_retrieval_metrics,
    log_api_call,
)

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Config - use defaults (can be overridden)
# ------------------------------------------------------------------

TOP_K = 5
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
GROQ_MODEL = "llama-3.1-70b-versatile"
TEMPERATURE = 0.0
MAX_TOKENS = 1024


# ------------------------------------------------------------------
# State — explicit fields, easy to serialize / inspect
# ------------------------------------------------------------------

@dataclass
class RagState:
    """LangGraph state for the RAG pipeline."""

    question: str
    top_k: int = TOP_K
    question_embedding: Optional[List[float]] = None
    retrieved_chunks: List[RetrievalResult] = field(default_factory=list)
    reranked_chunks: List[RetrievalResult] = field(default_factory=list)
    answer: str = ""
    citations: List[Dict[str, Any]] = field(default_factory=list)
    token_usage: Dict[str, int] = field(default_factory=dict)
    latency_ms: int = 0
    retrieval_method: str = "chroma_hybrid"
    reranker_model: str = "tfidf-fallback"
    run_id: str = ""
    include_images: bool = False


# ------------------------------------------------------------------
# Node implementations
# ------------------------------------------------------------------


def embed_question(state: RagState, chroma_path: str = "./chroma_data") -> RagState:
    """Node 1: Text → embedding (local HF, 0 cost)."""
    try:
        emb = get_embedding(state.question)
        return RagState(
            **{k: v for k, v in state.model_dump().items() if k != "question_embedding"},
            question_embedding=emb,
        )
    except Exception as e:
        logger.exception("Embedding failed")
        raise


def retrieve(state: RagState, chroma_path: str = "./chroma_data") -> RagState:
    """Node 2: Embedding → retrieve chunks from Chroma (hybrid: sem + keyword)."""

    qs = state.question_embedding
    if qs is None:
        raise ValueError("question_embedding must be set before retrieve")

    try:
        store = ChromaVectorStore(persist_path=chroma_path)

        # Semantic search
        sem_results = store.semantic_search(
            query_embedding=qs,
            n_results=state.top_k,
            where=None,
        )

        # Convert to RetrievalResult objects
        ids = sem_results.get("ids", [[]])[0] or []
        docs = sem_results.get("documents", [[]])[0] or []
        metas = sem_results.get("metadatas", [[]])[0] or []
        dists = sem_results.get("distances", [[]])[0] or []

        results = []
        for i in range(len(ids)):
            chunk_id = str(ids[i])
            doc = docs[i] if i < len(docs) else ""
            meta = metas[i] if i < len(metas) else {}
            dist = dists[i] if i < len(dists) else 2.0

            semantic_score = convert_distance_to_similarity(dist)
            keyword_score = simple_keyword_match_score(state.question, doc)

            results.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    document=doc,
                    metadata=meta,
                    semantic_score=semantic_score,
                    keyword_score=keyword_score,
                )
            )

        # Hybrid fusion
        alpha = 0.7
        for r in results:
            fused = alpha * r.semantic_score + (1 - alpha) * r.keyword_score
            r.keyword_score = fused  # Store fused score

        # Sort by fused score
        results.sort(key=lambda x: x.keyword_score, reverse=True)

        # Rerank with cross-encoder or TF-IDF fallback
        reranked = augment_with_reranker(results, state.question, top_k=state.top_k)

        return RagState(
            **{k: v for k, v in state.model_dump().items() if k not in ["retrieved_chunks", "reranked_chunks"]},
            retrieved_chunks=reranked,
        )

    except Exception as e:
        logger.exception("Retrieval failed")
        raise


def rerank(state: RagState) -> RagState:
    """Node 3: Rerank retrieved chunks (cross-encoder or TF-IDF fallback)."""

    if not state.retrieved_chunks:
        return RagState(**state.model_dump())

    # Apply reranker to existing results
    reranked = augment_with_reranker(state.retrieved_chunks, state.question, top_k=state.top_k)

    return RagState(
        **{k: v for k, v in state.model_dump().items() if k not in ["reranked_chunks"]},
        reranked_chunks=reranked,
    )


def generate(state: RagState) -> RagState:
    """Node 4: Reranked chunks + question → LLM answer (Groq free tier)."""

    context_chunks = state.reranked_chunks or []

    if not context_chunks:
        return RagState(
            **{k: v for k, v in state.model_dump().items() if k not in ["answer", "citations", "token_usage", "latency_ms"]},
            answer="I couldn't find any relevant information in the provided documents.",
            citations=[],
            token_usage={},
            latency_ms=0,
        )

    # Build context string from top chunks
    context_parts = []
    citations = []
    for i, r in enumerate(context_chunks[:5], start=1):
        text = r.document[:1000]
        context_parts.append(f"[Source {i}] {text}")

        citations.append({
            "source": f"chunk_{i}",
            "text": text[:200] + ("..." if len(text) > 200 else ""),
        })

    context = "\n\n".join(context_parts)

    # Groq prompt template
    prompt = f"""Answer the user's question based ONLY on the context below.

Context:
{context}

Question: {state.question}

Instructions:
- Answer directly using only the context provided.
- If the answer is not in the context, say "I don't have that information in the provided documents."
- Provide a concise answer (2-3 sentences max).
- Cite sources using [Source N] notation.

Answer:"""

    # Call Groq LLM
    start = time.time()
    try:
        answer, token_usage, latency_ms = call_llm(
            prompt=prompt,
            model=GROQ_MODEL,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
    except Exception as e:
        logger.exception("Groq LLM call failed")
        return RagState(
            **{k: v for k, v in state.model_dump().items() if k not in ["answer", "citations", "token_usage", "latency_ms"]},
            answer=f"Sorry, I encountered an error: {str(e)[:200]}",
            citations=[],
            token_usage={},
            latency_ms=0,
        )

    total_latency = int((time.time() - start) * 1000)

    return RagState(
        **{k: v for k, v in state.model_dump().items() if k not in ["answer", "citations", "token_usage", "latency_ms"]},
        answer=answer,
        citations=citations,
        token_usage=token_usage,
        latency_ms=total_latency,
    )


def log_run(state: RagState) -> RagState:
    """Node 5: Persist run metadata + retrieval metrics to /app/logs/ (free)."""

    run_id = state.run_id

    # Log structured chat turn
    log_chat_turn(
        run_id=run_id,
        session_id="",
        question=state.question,
        answer=state.answer,
        model=GROQ_MODEL,
        total_tokens=sum(state.token_usage.values()) if state.token_usage else 0,
        prompt_tokens=state.token_usage.get("prompt", 0),
        completion_tokens=state.token_usage.get("completion", 0),
        latency_ms=state.latency_ms,
        retrieval_count=len(state.retrieved_chunks),
        cost_usd=None,
        extra={"citations": state.citations},
    )

    log_retrieval_metrics(
        run_id=run_id,
        session_id="",
        question=state.question,
        retrieved_chunks=len(state.retrieved_chunks),
        reranked_chunks=len(state.reranked_chunks),
        fusion_alpha=0.7,
        top_k=state.top_k,
        embedding_model=EMBEDDING_MODEL,
        timestamp=None,
    )

    if state.token_usage:
        log_api_call(
            run_id=run_id,
            session_id="",
            service="groq",
            model=GROQ_MODEL,
            endpoint="/chat/completions",
            tokens_used=sum(state.token_usage.values()),
            latency_ms=state.latency_ms,
            cost_usd=None,
        )

    return RagState(**state.model_dump())


# ------------------------------------------------------------------
# Graph construction
# ------------------------------------------------------------------


def build_rag_graph(chroma_path: str = "./chroma_data") -> Any:
    """Build and return the LangGraph StateGraph for free-tier RAG."""

    memory = MemorySaver()
    graph = StateGraph(RagState)

    # Create partial functions with chroma_path
    import functools
    embed_fn = functools.partial(embed_question, chroma_path=chroma_path)
    retrieve_fn = functools.partial(retrieve, chroma_path=chroma_path)

    # Add nodes (in data flow order)
    graph.add_node("embed_question", embed_fn)
    graph.add_node("retrieve", retrieve_fn)
    graph.add_node("rerank", rerank)
    graph.add_node("generate", generate)
    graph.add_node("log_run", log_run)

    # Edges: START → embed_question → retrieve → rerank → generate → log_run → END
    graph.add_edge(START, "embed_question")
    graph.add_edge("embed_question", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "generate")
    graph.add_edge("generate", "log_run")
    graph.add_edge("log_run", END)

    # Compile with checkpoint memory (enables multi-turn conversation)
    app = graph.compile(checkpointer=memory)

    return app


# ------------------------------------------------------------------
# Convenience runner (entry point)
# ------------------------------------------------------------------


def run_rag(
    question: str,
    chroma_path: str = "./chroma_data",
    run_id: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> RagState:
    """End-to-end runner: embed → retrieve → rerank → generate → log.

    Returns final RagState (answer, citations, token_usage, latency).

    Usage:
        from src.rag.core.graph import run_rag
        result = run_rag("What is the capital of France?")
        print(result.answer)
    """

    if run_id is None:
        run_id = str(uuid.uuid4())

    # Initialize state
    initial_state = RagState(
        question=question,
        run_id=run_id,
    )

    # Build graph
    app = build_rag_graph(chroma_path=chroma_path)

    # Run — thread_id enables conversation memory
    final_state = app.invoke(
        initial_state,
        {"configurable": {"thread_id": thread_id or run_id}},
    )

    return final_state