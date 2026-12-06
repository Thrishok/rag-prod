"""Text chunking utilities for RAG ingestion.

Uses RecursiveCharacterTextSplitter from LangChain with custom settings
optimized for free-tier deployment.
"""

from __future__ import annotations

import logging
from typing import List

logger = logging.getLogger(__name__)


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    separators: List[str] = None,
) -> List[str]:
    """Split text into overlapping chunks.

    Args:
        text: The text to split
        chunk_size: Maximum characters per chunk
        chunk_overlap: Characters to overlap between chunks
        separators: Split markers (default: paragraph, newline, space)

    Returns:
        List of chunk strings
    """
    if not text or not text.strip():
        return []

    if separators is None:
        separators = ["\n\n\n", "\n\n", "\n", " ", ""]

    # Simple recursive chunking without external dependencies
    # This keeps chunks coherent by splitting on paragraphs first
    chunks = []

    # First, split by paragraph (double newline)
    paragraphs = text.split("\n\n")

    current_chunk = ""

    for para in paragraphs:
        if len(current_chunk) + len(para) + 2 <= chunk_size:
            # Add paragraph to current chunk
            if current_chunk:
                current_chunk += "\n\n"
            current_chunk += para
        else:
            # Paragraph doesn't fit, save current chunk
            if current_chunk.strip():
                chunks.append(current_chunk.strip())

            # Start new chunk with this paragraph
            if len(para) > chunk_size:
                # Paragraph too long, split by sentence or chars
                sub_chunks = _split_long_text(para, chunk_size, chunk_overlap)
                chunks.extend(sub_chunks)
                current_chunk = ""
            else:
                current_chunk = para

    # Don't forget the last chunk
    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    # Apply overlap between chunks
    if chunk_overlap > 0 and len(chunks) > 1:
        chunks = _apply_overlap(chunks, chunk_overlap)

    # Filter very short chunks
    chunks = [c for c in chunks if len(c.strip()) > 50]

    logger.debug(f"Split {len(text)} chars into {len(chunks)} chunks")
    return chunks


def _split_long_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split a long paragraph into chunks."""
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk.strip())

        # Move forward with overlap
        start = end - overlap
        if start >= len(text) - chunk_size:
            break

    return chunks


def _apply_overlap(chunks: List[str], overlap: int) -> List[str]:
    """Add overlap between consecutive chunks."""
    if len(chunks) <= 1:
        return chunks

    overlapped = [chunks[0]]

    for i in range(1, len(chunks)):
        prev = chunks[i - 1]
        curr = chunks[i]

        # Take last `overlap` chars from previous, prepend to current
        prefix = prev[-overlap:] if len(prev) > overlap else ""

        # If prefix already at start of current, don't duplicate
        if curr.startswith(prefix):
            overlapped.append(curr)
        elif prefix.strip():
            overlapped.append(prefix + curr)
        else:
            overlapped.append(curr)

    return overlapped


# ------------------------------------------------------------------
# Alternative: LangChain splitter (if available)
# ------------------------------------------------------------------


def chunk_text_langchain(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[str]:
    """Use LangChain's RecursiveCharacterTextSplitter if available."""
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n\n", "\n\n", "\n", " ", ""],
            length_function=len,
        )
        return splitter.split_text(text)
    except ImportError:
        logger.warning("LangChain not available, using built-in splitter")
        return chunk_text(text, chunk_size, chunk_overlap)