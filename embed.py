"""Local sentence-transformers embeddings (no API cost)."""

from __future__ import annotations

from typing import List, Optional

from sentence_transformers import SentenceTransformer

from config import settings

_model: Optional[SentenceTransformer] = None
_model_name: Optional[str] = None


def _get_model(model_name: str) -> SentenceTransformer:
    global _model, _model_name
    if _model is None or _model_name != model_name:
        print(f"Loading embedding model: {model_name}")
        _model = SentenceTransformer(model_name)
        _model_name = model_name
    return _model


def embed_text(text: str, model_name: Optional[str] = None) -> List[float]:
    model = _get_model(model_name or settings.embedding_model_name)
    return model.encode([text], normalize_embeddings=True)[0].tolist()


def embed_texts(texts: List[str], model_name: Optional[str] = None) -> List[List[float]]:
    model = _get_model(model_name or settings.embedding_model_name)
    vectors = model.encode(texts, normalize_embeddings=True)
    return [v.tolist() for v in vectors]
