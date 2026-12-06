"""Ingest a PDF into Chroma.

    python ingest.py data/sample_pdfs/report.pdf
    python ingest.py report.pdf --skip-vision --max-pages 20
    python ingest.py report.pdf --reset        # wipe the whole collection first
    python ingest.py report.pdf --append       # keep old chunks too

Pipeline: extract -> chunk -> embed -> store.
"""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path
from typing import Any, Dict, List

from chunk import split_text
from config import settings
from embed import embed_text, embed_texts
from extract import extract, page_to_text, summarize
from store import Store


def build_chunks(
    pages: List[Dict[str, Any]],
    pdf_name: str,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[List[str], List[Dict[str, Any]]]:
    texts: List[str] = []
    metadatas: List[Dict[str, Any]] = []
    chunk_index = 0

    for page in pages:
        content = page_to_text(page)
        chunks = split_text(content, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        for chunk in chunks:
            if len(chunk) < 30:
                continue

            texts.append(chunk)
            metadatas.append(
                {
                    "pdf_name": pdf_name,
                    "page_number": page["page_number"],
                    "chunk_index": chunk_index,
                    "has_tables": bool(page.get("tables")),
                    "has_images": bool(page.get("images")),
                    "ocr_applied": bool(page.get("ocr_applied")),
                    "char_length": len(chunk),
                }
            )
            chunk_index += 1

    return texts, metadatas


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a PDF into Chroma.")
    parser.add_argument("pdf_path", help="Path to the PDF")
    parser.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    parser.add_argument("--chunk-overlap", type=int, default=settings.chunk_overlap)
    parser.add_argument("--max-pages", type=int, default=None)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--skip-tables", action="store_true")
    parser.add_argument("--skip-vision", action="store_true")
    parser.add_argument("--append", action="store_true", help="Keep existing chunks (default: replace this PDF)")
    parser.add_argument("--reset", action="store_true", help="Delete ALL chunks in the collection first")
    args = parser.parse_args()

    pdf_path = Path(args.pdf_path)
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    pdf_name = pdf_path.stem
    store = Store()

    if args.reset:
        print("Resetting collection...")
        store.reset()
    elif not args.append:
        print(f"Replacing old chunks for '{pdf_name}' (use --append to keep them)...")
        store.delete_pdf(pdf_name)

    # 1. Extract
    pages = extract(
        pdf_path,
        ocr=not args.skip_ocr,
        tables=not args.skip_tables,
        vision=not args.skip_vision,
        max_pages=args.max_pages,
        max_images=args.max_images,
        ocr_dpi=settings.ocr_dpi,
        min_text_chars=settings.min_text_chars,
    )

    if not pages:
        raise SystemExit("No pages extracted.")

    # 2. Chunk
    texts, metadatas = build_chunks(pages, pdf_name, args.chunk_size, args.chunk_overlap)
    print(f"\nChunks created: {len(texts)}")

    if not texts:
        raise SystemExit("No chunks created. Nothing to store.")

    # 3. Embed + store in batches
    batch_size = 32
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        batch_meta = metadatas[start : start + batch_size]
        batch_ids = [str(uuid.uuid4()) for _ in batch_texts]

        embeddings = embed_texts(batch_texts)
        store.upsert(batch_ids, embeddings, batch_meta, batch_texts)

        done = min(start + batch_size, len(texts))
        print(f"  embedded/stored {done}/{len(texts)} chunks")

    # 4. Summary
    stats = summarize(pages)
    print("\n" + "=" * 56)
    print("Ingestion complete")
    print("=" * 56)
    print(f"  PDF:             {pdf_path.name}")
    print(f"  Pages:           {stats['pages']}")
    print(f"  OCR pages:       {stats['ocr_pages']}")
    print(f"  Tables:          {stats['tables']}")
    print(f"  Images:          {stats['images']} ({stats['image_descriptions']} described)")
    print(f"  Chunks stored:   {len(texts)}")
    print(f"  Total in Chroma: {store.count()}")
    print(f"  Embedding model: {settings.embedding_model_name}")
    print(f"  Vector store:    {settings.chroma_path}")
    print("=" * 56)

    # 5. Quick retrieval check
    result = store.search(embed_text("summarize the document"), 1)
    found = (result.get("ids") or [[]])[0]
    if found:
        page = result["metadatas"][0][0].get("page_number", "?")
        print(f"\nRetrieval check: OK (top hit: page {page})")
    else:
        print("\nRetrieval check: no results")


if __name__ == "__main__":
    main()
