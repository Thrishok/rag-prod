"""Retrieval helpers for Chroma DB + hybrid fusion + reranker.

FREE TIER: All logic runs locally. No paid API calls except Groq LLM.
"""

from __future__ import annotations

from typing import List, Tuple, Optional, Dict, Any
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Standardized retrieval output."""

    chunk_id: str
    document: str
    metadata: Dict[str, Any]
    semantic_score: float  # cosine similarity (0 to 1, after conversion)
    keyword_score: float  # simple match score
    reranker_score: Optional[float] = None


def convert_distance_to_similarity(distance: float) -> float:
    """Convert Chroma distance to cosine similarity.

    Chroma HNSW distance = 2 * (1 - cosine_similarity)
    So cosine_sim = 1 - distance / 2
    """
    return 1.0 - 0.5 * max(0.0, min(2.0, distance))


def simple_keyword_match_score(query: str, text: str) -> float:
    """Very simple: fraction of query tokens that appear in text (case-insensitive).

    Not BM25, but 0-cost and good enough for prototype.
    """
    q_tokens = set(query.lower().split())
    if not q_tokens:
        return 0.0
    t_tokens = set(text.lower().split())
    match = q_tokens & t_tokens
    return len(match) / len(q_tokens) if q_tokens else 0.0


def chroma_to_results(chroma_result: Dict[str, Any]) -> List[RetrievalResult]:
    """Convert raw Chroma query output to RetrievalResult list.

    chroma_result typically has: ids, documents, metadatas, distances
    """
    ids = chroma_result.get("ids", [[]])[0] or []
    docs = chroma_result.get("documents", [[]])[0] or []
    metadatas = chroma_result.get("metadatas", [[]])[0] or []
    dists = chroma_result.get("distances", [[]])[0] or []

    # Convert chroma distance (0 to 2) to cosine similarity (0 to 1)
    # chroma distance = 2 * (1 - cosine_similarity)
    # so cosine_sim = 1 - dist/2
    results = []
    for i in range(len(ids)):
        chunk_id = str(ids[i])
        document = docs[i] if i < len(docs) else ""
        metadata = metadatas[i] if i < len(metadatas) else {}
        dist = dists[i] if i < len(dists) else 2.0
        # Convert to cosine similarity in [0, 1]
        # dist ranges [0, 2] typically; clip just in case
        dist = max(0.0, min(2.0, dist))
        semantic_score = round(1.0 - 0.5 * dist, 4)  # [0, 1]

        # Simple keyword score on the document text
        kw_score = simple_keyword_match_score(
            document if document else "", document if document else ""
        )

        results.append(
            RetrievalResult(
                chunk_id=chunk_id,
                document=document,
                metadata=metadata,
                semantic_score=semantic_score,
                keyword_score=kw_score,
            )
        )
    return results


def hybrid_fuse(
    sem_scores: List[float],
    kw_scores: List[float],
    alpha: float = 0.7,
) -> List[float]:
    """Weighted fusion: alpha * sim_semantic + (1 - alpha) * sim_keyword.

    All scores expected in [0, 1] range.
    """
    if len(sem_scores) != len(kw_scores):
        raise ValueError("Score lists must have same length")
    return [round(alpha * s + (1 - alpha) * k, 4) for s, k in zip(sem_scores, kw_scores)]


# Module-level cache for TF-IDF (avoids re-fitting on every call)
_tfidf_vectorizer = None
_tfidf_matrix = None


def rerank_cross_encoder(
    pairs: List[Tuple[str, str]],  # (chunk_text, question)
    model_name: str = "rerank-english-v3.0",  # Cohere free tier, or use open-source
    top_n: int = None,
) -> List[float]:
    """Rerank chunk-text/question pairs.

    Try Cohere first (has free tier), fall back to TF-IDF cosine similarity.
    """
    global _tfidf_vectorizer, _tfidf_matrix

    import os

    # --- Try Cohere (free tier) ---
    try:
        import cohere
        co = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY", ""))
        if co.api_key:
            response = co.rerank(
                model=model_name,
                queries=[q for _, q in pairs],
                documents=[t for t, _ in pairs],
                top_n=top_n or len(pairs),
            )
            scores = [0.0] * len(pairs)
            for item in response.results:
                scores[item.index] = item.score
            # Normalize scores to ~0-1 range (Cohere returns varying ranges)
            if scores and max(scores) > 0:
                scores = [round(s / max(scores), 4) for s in scores]
            return scores
    except Exception as e:
        logger.warning(f"Cohere reranker failed: {e}. Falling back to TF-IDF.")

    # --- Fallback: TF-IDF cosine similarity (0 cost, no API) ---
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        if _tfidf_vectorizer is None:
            _tfidf_vectorizer = TfidfVectorizer(stop_words="english")
            _tfidf_matrix = _tfidf_vectorizer.fit_transform(
                [t for t, _ in pairs]
            )
        # Use cached matrix
        vectors = _tfidf_matrix
        q_vec = _tfidf_vectorizer.transform([q for q, _ in pairs])
        sims = cosine_similarity(q_vec, vectors).diagonal().tolist()
        # TF-IDF cosine is [-1, 1], convert to [0, 1]
        scores = [round((s + 1) / 2, 4) for s in sims]
        return scores
    except Exception as e2:
        logger.warning(f"TF-IDF fallback also failed: {e2}. Returning uniform 1.0.")
        return [1.0] * len(pairs)


def augment_with_reranker(
    results: List[RetrievalResult],
    question: str,
    top_k: int = 5,
) -> List[RetrievalResult]:
    """Apply cross-encoder reranker to existing retrieval results.

    Improves relevance without changing the vector store.
    """
    if not results:
        return results

    # Prepare (chunk_text, question) pairs for top_k results
    pairs = [
        (r.document[:512], question) for r in results[:top_k * 2]
    ]

    # Get rerank scores
    rerank_scores = rerank_cross_encoder(pairs, top_n=len(results))

    # Apply rerank scores: sort by rerank score descending
    for i, result in enumerate(results):
        if i < len(rerank_scores):
            result.reranker_score = rerank_scores[i]

    # Sort by reranker score if available, otherwise keep original order
    if any(r.reranker_score is not None for r in results):
        sorted_results = sorted(
            results, key=lambda r: (r.reranker_score or 0), reverse=True
        )
        return sorted_results[:top_k]

    return results[:top_k]
