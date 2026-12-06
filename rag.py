"""Retrieval + answer generation."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from config import settings
from embed import embed_text
from llm import chat
from store import Store


def _log_turn(entry: dict[str, Any]) -> None:
    """Append one JSON line to logs/chat.jsonl. Never breaks a chat."""
    try:
        log_dir = Path(settings.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(log_dir / "chat.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001,S110 - logging must never break chat
        pass


def answer_question(question: str) -> dict[str, Any]:
    """Retrieve chunks from Pinecone, ask Groq, return answer + sources."""
    started = time.time()
    run_id = str(uuid.uuid4())

    store = Store()
    if store.count() == 0:
        return {
            "answer": (
                "The document database is empty. Ingest a PDF first:\n\n"
                "    python ingest.py data/sample_pdfs/your-file.pdf"
            ),
            "sources": [],
            "tokens": {},
            "latency_ms": 0,
        }

    hits = store.search(embed_text(question), settings.top_k)

    sources: list[dict[str, Any]] = []
    context_parts: list[str] = []

    for hit in hits:
        context_parts.append(f"[{hit['pdf']}, page {hit['page']}]\n{hit['text']}")
        sources.append(
            {
                "chunk_id": hit["id"],
                "pdf_name": hit["pdf"],
                "page_number": hit["page"],
                "similarity": hit["similarity"],
                "text": hit["text"],
            }
        )

    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""Answer the question using ONLY the context below.

Context:
{context}

Question: {question}

Rules:
- If the answer is not in the context, say "I don't have that information in the provided documents."
- Cite pages like [page 12].
- Be concise.

Answer:"""

    response = chat(prompt)
    latency_ms = int((time.time() - started) * 1000)

    _log_turn(
        {
            "run_id": run_id,
            "question": question,
            "answer": response["answer"],
            "model": settings.groq_model_name,
            "tokens": response["usage"],
            "latency_ms": latency_ms,
            "sources": [
                {"page": s["page_number"], "similarity": s["similarity"]}
                for s in sources
            ],
        }
    )

    return {
        "answer": response["answer"],
        "sources": sources,
        "tokens": response["usage"],
        "latency_ms": latency_ms,
    }
