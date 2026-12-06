"""Retrieval + answer generation."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

from config import settings
from embed import embed_text
from llm import chat
from store import Store


def _log_turn(entry: Dict[str, Any]) -> None:
    """Append one JSON line to logs/chat.jsonl. Never breaks a chat."""
    try:
        log_dir = Path(settings.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(log_dir / "chat.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def answer_question(question: str) -> Dict[str, Any]:
    """Retrieve chunks from Chroma, ask Groq, return answer + sources."""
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

    query_embedding = embed_text(question)
    results = store.search(query_embedding, settings.top_k)

    ids = (results.get("ids") or [[]])[0] or []
    documents = (results.get("documents") or [[]])[0] or []
    metadatas = (results.get("metadatas") or [[]])[0] or []
    distances = (results.get("distances") or [[]])[0] or []

    sources: List[Dict[str, Any]] = []
    context_parts: List[str] = []

    for index, chunk_id in enumerate(ids):
        document = documents[index] if index < len(documents) else ""
        metadata = metadatas[index] if index < len(metadatas) else {}
        distance = distances[index] if index < len(distances) else 1.0
        similarity = round(max(0.0, 1.0 - float(distance)), 4)

        page = metadata.get("page_number", "?")
        name = metadata.get("pdf_name", "document")
        context_parts.append(f"[{name}, page {page}]\n{document}")

        sources.append(
            {
                "chunk_id": str(chunk_id),
                "pdf_name": name,
                "page_number": page,
                "similarity": similarity,
                "text": document,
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
