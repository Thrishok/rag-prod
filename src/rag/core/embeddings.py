"""Embedding client — local HuggingFace sentence-transformers, 0 cost API.

Uses: BAAI/bge-small-en-v1.5 (384 dims)
Runs entirely on-device — no API costs, works offline.
"""

from __future__ import annotations

from typing import List, Optional
import time
import logging

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    _HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    _HAS_SENTENCE_TRANSFORMERS = False

logger = logging.getLogger(__name__)

# Module-level model (loaded lazily)
_model: Optional["SentenceTransformer"] = None
_model_name_global: Optional[str] = None


def _get_model(model_name: str = "BAAI/bge-small-en-v1.5") -> "SentenceTransformer":
    """Load / cache the SentenceTransformer model."""
    global _model, _model_name_global
    if _model is None or _model_name_global != model_name:
        _model_name_global = model_name
        logger.info(f"Loading embedding model: {model_name}")
        _model = SentenceTransformer(model_name)
        logger.info(
            f"Model loaded — dim: {_model.get_sentence_embedding_dimension()}"
        )
    return _model


def get_embedding(
    text: str,
    model_name: str = "BAAI/bge-small-en-v1.5",
    normalize: bool = True,
) -> List[float]:
    """Return a 384-dim embedding vector for `text`.

    In production, these are pre-computed at ingestion and stored in Chroma.
    At query time, we embed the single question and search.
    """
    start = time.time()
    model = _get_model(model_name)
    emb = model.encode([text], normalize_embeddings=normalize)[0]
    elapsed = time.time() - start
    logger.debug(f"Embedding generated in {elapsed:.3f}s, dim={len(emb)}")
    return emb.tolist()


def get_embeddings_batch(
    texts: List[str],
    model_name: str = "BAAI/bge-small-en-v1.5",
    normalize: bool = True,
) -> List[List[float]]:
    """Batch-embed a list of texts — useful at ingestion time."""
    model = _get_model(model_name)
    embs = model.encode(texts, normalize_embeddings=normalize)
    return [emb.tolist() for emb in embs]
