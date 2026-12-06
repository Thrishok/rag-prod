#!/usr/bin/env python3
"""CLI script to ingest a PDF into the Chroma vector store.

Usage:
    python scripts/ingest_pdf.py path/to/document.pdf

This script:
1. Reads the PDF using PyMuPDF
2. Splits it into chunks (1000 characters + 200 overlap)
3. Embeds each chunk using local BAAI/bge-small-en-v1.5
4. Stores chunks in Chroma DB with metadata

For demo:
    python scripts/ingest_pdf.py data/sample_pdfs/sample.pdf
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import uuid
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag.config import settings
from src.rag.core.embeddings import get_embeddings_batch
from src.rag.core.vector_store import ChromaVectorStore
from src.rag.core.chunking import chunk_text

logger = logging.getLogger(__name__)


def extract_pdf_text(pdf_path: str) -> list[dict]:
    """Extract text from PDF using PyMuPDF (fitz).

    Returns:
        List of dicts: [{"page_number": 1, "text": "...", "has_tables": bool, "has_images": bool}, ...]
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        logger.error("PyMuPDF not installed. Run: pip install pymupdf")
        sys.exit(1)

    doc = fitz.open(pdf_path)
    pages = []

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")

        # Detect tables (simple heuristic: look for | or tabular patterns)
        text_lower = text.lower()
        has_tables = "|" in text or "table" in text_lower[:500]

        # Detect images
        has_images = len(page.get_images()) > 0

        pages.append({
            "page_number": page_num,
            "text": text,
            "has_tables": has_tables,
            "has_images": has_images,
        })

    doc.close()
    logger.info(f"Extracted {len(pages)} pages from {pdf_path}")
    return pages


def detect_tables_simple(text: str) -> bool:
    """Simple table detection heuristic."""
    # Look for pipe characters (markdown tables) or tabular patterns
    lines = text.split("\n")
    for line in lines[:20]:  # Check first 20 lines
        if "|" in line or ("\t" in line and len(line.split("\t")) >= 3):
            return True
    return False


def main():
    parser = argparse.ArgumentParser(
        description="Ingest a PDF into the RAG vector store.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/ingest_pdf.py data/sample_pdfs/report.pdf
    python scripts/ingest_pdf.py /path/to/document.pdf --chunk-size 500
        """,
    )
    parser.add_argument("pdf_path", type=str, help="Path to the PDF file")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="Character size per chunk (default: 1000)",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
        help="Character overlap between chunks (default: 200)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results to retrieve during testing (default: 5)",
    )

    args = parser.parse_args()

    # Validate PDF path
    pdf_path = Path(args.pdf_path)
    if not pdf_path.exists():
        logger.error(f"PDF not found: {pdf_path}")
        sys.exit(1)

    pdf_name = pdf_path.stem

    # ------------------------------------------------------------------
    # Initialize Chroma vector store
    # ------------------------------------------------------------------
    store = ChromaVectorStore(persist_path=settings.chroma_path)

    # ------------------------------------------------------------------
    # Extract text from PDF
    # ------------------------------------------------------------------
    logger.info(f"Extracting text from: {pdf_path}")
    pages = extract_pdf_text(str(pdf_path))

    if not pages:
        logger.error("No pages extracted from PDF!")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Process pages into chunks
    # ------------------------------------------------------------------
    chunk_index = 0
    embeddings_generated = 0
    chunks_created = 0

    # Get embedding model name from settings
    embedding_model = settings.embedding_model_name

    batch_texts = []  # Batch texts for embedding
    batch_metadata = []  # Corresponding metadata
    batch_ids = []  # Corresponding IDs

    for page_data in pages:
        page_num = page_data["page_number"]
        text = page_data["text"]
        has_tables = page_data["has_tables"]
        has_images = page_data["has_images"]

        # Chunk the page text
        chunks = chunk_text(
            text,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )

        for chunk_text in chunks:
            if not chunk_text.strip():
                continue

            # Detect tables in chunk
            chunk_has_tables = detect_tables_simple(chunk_text)

            # Generate unique ID
            chunk_id = str(uuid.uuid4())

            batch_texts.append(chunk_text)
            batch_metadata.append({
                "pdf_name": pdf_name,
                "page_number": page_num,
                "chunk_index": chunk_index,
                "has_tables": chunk_has_tables or has_tables,
                "has_images": has_images,
                "char_length": len(chunk_text),
            })
            batch_ids.append(chunk_id)
            chunk_index += 1
            chunks_created += 1

            # Process in batches of 32 for efficiency
            if len(batch_texts) >= 32:
                # Embed batch
                embeddings = get_embeddings_batch(batch_texts, model_name=embedding_model)
                embeddings_generated += len(embeddings)

                # Upsert to Chroma
                for i, (eid, emb, meta, doc) in enumerate(zip(batch_ids, embeddings, batch_metadata, batch_texts)):
                    store.upsert_chunk(id=eid, embedding=emb, metadata=meta, document=doc)

                logger.info(f"Upserted {len(batch_ids)} chunks to Chroma")

                # Reset batches
                batch_texts = []
                batch_metadata = []
                batch_ids = []

    # Process remaining items in final batch
    if batch_texts:
        embeddings = get_embeddings_batch(batch_texts, model_name=embedding_model)
        embeddings_generated += len(embeddings)

        for i, (eid, emb, meta, doc) in enumerate(zip(batch_ids, embeddings, batch_metadata, batch_texts)):
            store.upsert_chunk(id=eid, embedding=emb, metadata=meta, document=doc)

        logger.info(f"Upserted {len(batch_ids)} chunks to Chroma")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    total_chunks = store.count()

    print("\n" + "=" * 60)
    print("Ingestion Complete!")
    print("=" * 60)
    print(f"  PDF:             {pdf_name}")
    print(f"  Pages:           {len(pages)}")
    print(f"  Chunks created:  {chunks_created}")
    print(f"  Embeddings made: {embeddings_generated}")
    print(f"  Total in DB:     {total_chunks}")
    print(f"  Vector store:    {settings.chroma_path}")
    print(f"  Embedding model: {embedding_model}")
    print("=" * 60 + "\n")

    # ------------------------------------------------------------------
    # Test query
    # ------------------------------------------------------------------
    print("Testing retrieval with sample query...")
    from src.rag.core.embeddings import get_embedding

    test_query = "summarize the content"
    test_emb = get_embedding(test_query)
    results = store.semantic_search(test_emb, n_results=3)

    if results.get("ids") and results["ids"][0]:
        print(f"✓ Retrieval test successful! Found {len(results['ids'][0])} results.")
    else:
        print("⚠ Retrieval test returned no results.")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    main()