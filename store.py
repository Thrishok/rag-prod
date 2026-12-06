"""Chroma DB wrapper — local, persistent, no external infrastructure."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import chromadb

from config import settings


class Store:
    def __init__(
        self,
        path: Optional[str] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        self.path = path or settings.chroma_path
        self.name = collection_name or settings.chroma_collection_name
        self.client = chromadb.PersistentClient(path=self.path)
        self.collection = self.client.get_or_create_collection(
            name=self.name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]],
        documents: List[str],
    ) -> None:
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents,
        )

    def search(self, embedding: List[float], k: int) -> Dict[str, Any]:
        return self.collection.query(
            query_embeddings=[embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

    def count(self) -> int:
        return self.collection.count()

    def delete_pdf(self, pdf_name: str) -> None:
        self.collection.delete(where={"pdf_name": pdf_name})

    def reset(self) -> None:
        """Delete every chunk in the collection and start fresh."""
        self.client.delete_collection(self.name)
        self.collection = self.client.get_or_create_collection(
            name=self.name,
            metadata={"hnsw:space": "cosine"},
        )
