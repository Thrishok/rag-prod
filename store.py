"""Pinecone vector store.

This module does one job: keep the document chunks in Pinecone and find the
closest ones for a question.

The index is created automatically on first use. It must use the same number
of dimensions as the embedding model (384 for BAAI/bge-small-en-v1.5).
"""

from pinecone import NotFoundError, Pinecone, ServerlessSpec

from config import settings

# The Pinecone free tier only supports AWS us-east-1.
CLOUD = "aws"
REGION = "us-east-1"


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
        """How many chunks are currently stored."""
        return self.index.describe_index_stats().total_vector_count

    def delete_pdf(self, pdf_name):
        """Remove every chunk that came from one PDF."""
        try:
            self.index.delete(filter={"pdf_name": {"$eq": pdf_name}})
        except NotFoundError:
            pass  # the index is empty, so there is nothing to delete

    def reset(self):
        """Remove every chunk in the index."""
        try:
            self.index.delete(delete_all=True)
        except NotFoundError:
            pass  # the index is already empty
