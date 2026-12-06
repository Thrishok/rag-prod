"""Structured JSON logging for the RAG pipeline.

Free-tier approach: Write logs to /app/logs/ (HF Spaces) or ./logs/ (local).
Each run gets its own JSONL file with traceable IDs for debugging.

Usage:
    from src.rag.observability.logging import log_chat_turn

    log_chat_turn(
        run_id="uuid-string",
        question="What is this document about?",
        answer="This document is about...",
        token_usage={"prompt": 100, "completion": 50, "total": 150},
        latency_ms=123,
    )
"""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime
from typing import Dict, Any, List, Optional

from pydantic import BaseModel


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

LOG_DIR = os.getenv("LOG_DIR", "/app/logs")


def ensure_log_dir() -> None:
    """Ensure log directory exists."""
    os.makedirs(LOG_DIR, exist_ok=True)


# ------------------------------------------------------------------
# Log schemas (typed, self-documenting)
# ------------------------------------------------------------------


class ChatTurnLog(BaseModel):
    """Single chat turn log entry."""

    run_id: str
    session_id: str = ""
    question: str
    answer: str
    model: str
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int
    retrieval_count: int = 0
    cost_usd: Optional[float] = None
    timestamp: str = ""
    citations: List[Dict[str, Any]] = []
    extra: Dict[str, Any] = {}

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return self.model_dump_json()


class RetrievalLog(BaseModel):
    """Retrieval metrics for a single turn."""

    run_id: str
    session_id: str = ""
    question: str
    retrieved_chunks: int = 0
    reranked_chunks: int = 0
    fusion_alpha: float = 0.7
    top_k: int = 5
    embedding_model: str = "bge-small-en-v1.5"
    timestamp: str = ""
    chunk_scores: List[Dict[str, Any]] = []
    extra: Dict[str, Any] = {}

    def to_json(self) -> str:
        return self.model_dump_json()


class APICallLog(BaseModel):
    """LLM / API call metrics."""

    run_id: str
    session_id: str = ""
    service: str = "groq"  # or "cohere", "embeddings", etc.
    model: str = ""
    endpoint: str = ""
    tokens_used: int = 0
    latency_ms: int = 0
    cost_usd: Optional[float] = None
    status: str = "success"
    timestamp: str = ""

    def to_json(self) -> str:
        return self.model_dump_json()


# ------------------------------------------------------------------
# Logging functions
# ------------------------------------------------------------------


def _write_log(filename: str, entry: str) -> None:
    """Append a JSON line to the log file."""
    ensure_log_dir()
    log_path = os.path.join(LOG_DIR, filename)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(entry + "\n")


def log_chat_turn(
    run_id: str,
    session_id: str,
    question: str,
    answer: str,
    model: str,
    total_tokens: int,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    latency_ms: int = 0,
    retrieval_count: int = 0,
    cost_usd: Optional[float] = None,
    citations: List[Dict[str, Any]] = None,
    extra: Dict[str, Any] = None,
) -> None:
    """Log a chat turn with all relevant metrics."""

    log_entry = ChatTurnLog(
        run_id=run_id,
        session_id=session_id,
        question=question,
        answer=answer,
        model=model,
        total_tokens=total_tokens,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        retrieval_count=retrieval_count,
        cost_usd=cost_usd,
        timestamp=datetime.utcnow().isoformat(),
        citations=citations or [],
        extra=extra or {},
    )

    _write_log(f"{run_id}.jsonl", log_entry.to_json())


def log_retrieval_metrics(
    run_id: str,
    session_id: str,
    question: str,
    retrieved_chunks: int,
    reranked_chunks: int,
    fusion_alpha: float,
    top_k: int,
    embedding_model: str,
    timestamp: Optional[str] = None,
    chunk_scores: List[Dict[str, Any]] = None,
    extra: Dict[str, Any] = None,
) -> None:
    """Log retrieval-specific metrics."""

    log_entry = RetrievalLog(
        run_id=run_id,
        session_id=session_id,
        question=question,
        retrieved_chunks=retrieved_chunks,
        reranked_chunks=reranked_chunks,
        fusion_alpha=fusion_alpha,
        top_k=top_k,
        embedding_model=embedding_model,
        timestamp=timestamp or datetime.utcnow().isoformat(),
        chunk_scores=chunk_scores or [],
        extra=extra or {},
    )

    _write_log(f"{run_id}.jsonl", log_entry.to_json())


def log_api_call(
    run_id: str,
    session_id: str,
    service: str,
    model: str,
    endpoint: str,
    tokens_used: int,
    latency_ms: int,
    cost_usd: Optional[float] = None,
    status: str = "success",
) -> None:
    """Log raw API call metrics."""

    log_entry = APICallLog(
        run_id=run_id,
        session_id=session_id,
        service=service,
        model=model,
        endpoint=endpoint,
        tokens_used=tokens_used,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        timestamp=datetime.utcnow().isoformat(),
        status=status,
    )

    _write_log(f"{run_id}.jsonl", log_entry.to_json())


def log_structured(
    run_id: str,
    event_type: str,
    payload: Dict[str, Any],
    session_id: str = "",
) -> None:
    """Generic structured logger for custom events."""

    entry = {
        "run_id": run_id,
        "session_id": session_id,
        "event_type": event_type,
        "timestamp": datetime.utcnow().isoformat(),
        "payload": payload,
    }

    _write_log(f"{run_id}.jsonl", json.dumps(entry))


# ------------------------------------------------------------------
# Helper: read logs (for debugging / audit)
# ------------------------------------------------------------------


def read_run_logs(run_id: str) -> List[Dict[str, Any]]:
    """Read all log entries for a given run_id."""
    ensure_log_dir()
    log_path = os.path.join(LOG_DIR, f"{run_id}.jsonl")

    if not os.path.exists(log_path):
        return []

    entries = []
    with open(log_path, "r") as f:
        for line in f:
            try:
                entries.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue

    return entries