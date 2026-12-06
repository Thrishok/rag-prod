"""Chroma DB vector store — 0 cost, no vendor lock-in.

FREE TIER: Persistent client stores data on disk (/chroma_data or /tmp/chroma on HF Spaces).
Works locally and on Hugging Face Spaces identical code.
"""

from __future__ import annotations

from typing import List, Optional, Dict, Any, Tuple
import logging

import chromadb

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """Chroma DB vector store for RAG chunk retrieval.

    Free tier friendly:
    - Persistent client (stores to disk)
    - No API keys needed
    - Same code runs locally + on HF Spaces
    - Metadata filtering works natively
    """

    def __init__(self, persist_path: str = "./chroma_data"):
        """Initialize Chroma persistent client.

        Args:
            persist_path: Disk path for data persistence.
                Local: ./chroma_data
                HF Spaces: /tmp/chroma (auto-mounted persistent volume)
        """
        self.client = chromadb.PersistentClient(path=persist_path)
        self.collection = self.client.get_or_create_collection(
            name="rag_chunks",
            metadata={"hnsw": True},  # HNSW for fast ANN search
        )
        logger.info(
            f"Chroma DB initialized at {persist_path}, collection: rag_chunks"
        )

    def upsert_chunk(
        self,
        id: str,
        embedding: List[float],
        metadata: Dict[str, Any],
        document: str,
    ) -> None:
        """Insert or update a chunk in Chroma.

        Args:
            id: Unique chunk UUID
            embedding: 384-dim list (bge-small-en-v1.5)
            metadata: Dict with pdf_name, page_number, has_tables, etc.
            document: Full chunk text
        """
        self.collection.upsert(
            ids=[id],
            embeddings=[embedding],
            metadatas=[metadata],
            documents=[document],
        )
        logger.debug(f"Upserted chunk id={id}")

    def semantic_search(
        self,
        query_embedding: List[float],
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Search by vector similarity (cosine).

        Args:
            query_embedding: 384-dim query vector
            n_results: How many chunks to return
            where: Metadata filter dict (e.g., {"has_tables": False})

        Returns:
        Chroma query result dict with ids, documents, metadatas, distances
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["metadatas", "documents", "distances", "ids"],
            where=where,
        )
        return results

    def query_with_metadata(
        self, where: Dict[str, Any], n_results: int = 5
    ) -> Dict[str, Any]:
        """Get chunks filtered by metadata (no embedding needed).

        Useful for: filtering by page_number, has_tables, pdf_name, etc.
        """
        results = self.collection.get(
            where=where,
            include=["metadatas", "documents", "ids"],
        )
        return results

    def count(self) -> int:
        """Return total chunk count in collection."""
        return self.collection.count()


# ------------------------------------------------------------------
# Convenience function for quick start
# ------------------------------------------------------------------

def create_chroma_store(persist_path: str = "./chroma_data") -> ChromaVectorStore:
    """Factory function to create a ChromaVectorStore instance."""
    return ChromaVectorStore(persist_path=persist_path)
