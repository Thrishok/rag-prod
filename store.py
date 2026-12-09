"""Pinecone vector store.

This module does one job: keep the document chunks in Pinecone and find the
closest ones for a question.

The index is created automatically on first use. It must use the same number
of dimensions as the embedding model (384 for BAAI/bge-small-en-v1.5).
"""

from typing import Any

from pinecone import NotFoundError, Pinecone, ServerlessSpec

from config import settings

# The Pinecone free tier only supports AWS us-east-1.
CLOUD = "aws"
REGION = "us-east-1"

# Chat logs get their own namespace so they never show up in document search.
CHAT_LOG_NAMESPACE = "chat-logs"


def _log_metadata(entry: dict[str, Any]) -> dict[str, Any]:
    """Flatten one Q&A turn. Pinecone metadata allows str, int, float, bool, list[str]."""
    tokens = entry.get("tokens") or {}
    return {
        "timestamp": entry["timestamp"],
        "question": entry["question"],
        "answer": entry["answer"],
        "model": entry["model"],
        "latency_ms": int(entry["latency_ms"]),
        "pages": [str(page) for page in entry.get("pages", [])],
        "prompt_tokens": int(tokens.get("prompt", 0)),
        "completion_tokens": int(tokens.get("completion", 0)),
        "total_tokens": int(tokens.get("total", 0)),
    }


def _ids_in(page: Any) -> list[str]:
    """The SDK yields either plain lists of ids or ListResponse objects."""
    items = page if isinstance(page, (list, tuple)) else getattr(page, "vectors", [])
    return [item if isinstance(item, str) else item.id for item in items]


class Store:
    def __init__(self):
        if not settings.pinecone_api_key:
            raise ValueError("PINECONE_API_KEY is missing from .env")

        pinecone = Pinecone(api_key=settings.pinecone_api_key)
        name = settings.pinecone_index_name

        if pinecone.has_index(name):
            dimension = pinecone.describe_index(name).dimension
            if dimension is not None and dimension != settings.embedding_dim:
                raise ValueError(
                    f"Index '{name}' uses {dimension} dimensions, but the embedding "
                    f"model produces {settings.embedding_dim}. Delete the index in "
                    "Pinecone and run again."
                )
        else:
            pinecone.create_index(
                name=name,
                dimension=settings.embedding_dim,
                metric="cosine",
                spec=ServerlessSpec(cloud=CLOUD, region=REGION),
                timeout=120,  # wait until the index is ready
            )

        self.index = pinecone.index(name=name)

    def add(self, ids, embeddings, texts, metadatas):
        """Save a batch of chunks. Text and metadata travel with each vector."""
        vectors = [
            {"id": chunk_id, "values": vector, "metadata": {**meta, "text": text}}
            for chunk_id, vector, text, meta in zip(ids, embeddings, texts, metadatas)
        ]
        # Pinecone splits large batches into requests of 100 for us.
        self.index.upsert(vectors=vectors, show_progress=False)

    def search(self, embedding, k=5):
        """Return the k most similar chunks, best first."""
        response = self.index.query(
            vector=embedding,
            top_k=k,
            include_metadata=True,
        )

        hits = []
        for match in response.matches:
            metadata = match.metadata or {}
            hits.append(
                {
                    "id": match.id,
                    "text": metadata.get("text", ""),
                    "page": metadata.get("page_number", "?"),
                    "pdf": metadata.get("pdf_name", "document"),
                    "similarity": round(match.score, 4),
                }
            )
        return hits

    def count(self):
        """How many document chunks are stored (chat logs are excluded)."""
        stats = self.index.describe_index_stats()
        by_namespace = getattr(stats, "namespaces", None) or {}
        if by_namespace:
            # The SDK names the default namespace "__default__", older ones use "".
            summary = by_namespace.get("__default__") or by_namespace.get("")
            return summary.vector_count if summary else 0
        return stats.total_vector_count

    def log_turn(self, embedding, entry):
        """Save one Q&A turn in Pinecone so it survives restarts.

        The id starts with the timestamp, which keeps the log ordered and makes
        "newest first" a simple string sort.
        """
        vector = {
            "id": f"{entry['timestamp']}-{entry['run_id'][:8]}",
            "values": embedding,
            "metadata": _log_metadata(entry),
        }
        try:
            self.index.upsert(
                vectors=[vector], namespace=CHAT_LOG_NAMESPACE, show_progress=False
            )
        except Exception:  # noqa: BLE001,S110 - logging must never break a chat
            pass

    def recent_logs(self, limit=20):
        """Return the newest Q&A turns, newest first."""
        ids: list[str] = []
        for page in self.index.list(namespace=CHAT_LOG_NAMESPACE):
            ids.extend(_ids_in(page))

        newest = sorted(ids, reverse=True)[:limit]
        if not newest:
            return []

        fetched = self.index.fetch(ids=newest, namespace=CHAT_LOG_NAMESPACE)
        return [
            dict(fetched.vectors[vector_id].metadata or {})
            for vector_id in newest
            if vector_id in fetched.vectors
        ]

    def delete_pdf(self, pdf_name):
        """Remove every chunk that came from one PDF."""
        try:
            self.index.delete(filter={"pdf_name": {"$eq": pdf_name}})
        except NotFoundError:
            pass  # the index is empty, so there is nothing to delete

    def reset(self):
        """Remove every document chunk (chat logs are kept)."""
        try:
            self.index.delete(delete_all=True, namespace="__default__")
        except NotFoundError:
            pass  # the index is already empty
