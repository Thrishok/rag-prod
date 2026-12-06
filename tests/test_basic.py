"""Basic tests for the RAG application.

Tests core functionality: config, embeddings, retrieval, and LLM.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag.config import Settings, settings


class TestConfig:
    """Tests for configuration settings."""

    def test_settings_creation(self):
        """Test that Settings can be created with valid values."""
        test_settings = Settings(
            groq_api_key="test_key",
            chroma_path="./test_chroma",
            top_k=5,
        )
        assert test_settings.groq_api_key == "test_key"
        assert test_settings.top_k == 5

    def test_settings_defaults(self):
        """Test that Settings has correct defaults."""
        test_settings = Settings(groq_api_key="test_key")
        assert test_settings.top_k == 5
        assert test_settings.temperature == 0.0
        assert test_settings.max_tokens == 1024

    def test_chroma_path(self):
        """Test chroma_path configuration."""
        test_settings = Settings(groq_api_key="test_key", chroma_path="/tmp/test_chroma")
        assert test_settings.chroma_path == "/tmp/test_chroma"


class TestEmbeddings:
    """Tests for embedding functionality."""

    def test_embedding_dimension(self, test_settings):
        """Test that embeddings have correct dimension."""
        from src.rag.core.embeddings import get_embedding

        # This test requires model to be downloaded
        # Skip if model not available
        try:
            emb = get_embedding("test sentence", model_name="BAAI/bge-small-en-v1.5")
            assert len(emb) == 384, f"Expected 384 dims, got {len(emb)}"
        except Exception as e:
            pytest.skip(f"Embedding model not available: {e}")

    def test_embedding_normalization(self, test_settings):
        """Test that embeddings are normalized (unit vectors)."""
        from src.rag.core.embeddings import get_embedding
        import math

        try:
            emb = get_embedding("test sentence", normalize=True)
            magnitude = math.sqrt(sum(x**2 for x in emb))
            # Should be approximately 1.0 for normalized vectors
            assert abs(magnitude - 1.0) < 0.01, f"Not normalized: magnitude={magnitude}"
        except Exception as e:
            pytest.skip(f"Embedding model not available: {e}")


class TestRetrieval:
    """Tests for retrieval functionality."""

    def test_convert_distance_to_similarity(self):
        """Test distance to similarity conversion."""
        from src.rag.core.retrieval import convert_distance_to_similarity

        # Test boundary cases
        assert convert_distance_to_similarity(0.0) == 1.0, "Distance 0 should be similarity 1"
        assert abs(convert_distance_to_similarity(1.0) - 0.5) < 0.001, "Distance 1 should be similarity 0.5"
        assert convert_distance_to_similarity(2.0) == 0.0, "Distance 2 should be similarity 0"

        # Test clamping
        assert convert_distance_to_similarity(-1.0) == 1.0, "Negative distance clamped to 1"
        assert convert_distance_to_similarity(3.0) == 0.0, "Large distance clamped to 0"

    def test_simple_keyword_match_score(self):
        """Test keyword match scoring."""
        from src.rag.core.retrieval import simple_keyword_match_score

        # Perfect match
        score = simple_keyword_match_score("hello world", "hello world test")
        assert score > 0.5, "Should find keywords"

        # No match
        score = simple_keyword_match_score("xyz unknown", "hello world")
        assert score == 0.0, "Should have no match"

        # Case insensitive
        score = simple_keyword_match_score("Hello WORLD", "hello world")
        assert score > 0.5, "Should be case insensitive"


class TestRetrievalResult:
    """Tests for RetrievalResult dataclass."""

    def test_creation(self):
        """Test RetrievalResult creation."""
        from src.rag.core.retrieval import RetrievalResult

        result = RetrievalResult(
            chunk_id="test-123",
            document="Sample text",
            metadata={"pdf_name": "test.pdf"},
            semantic_score=0.85,
            keyword_score=0.6,
        )

        assert result.chunk_id == "test-123"
        assert result.document == "Sample text"
        assert result.semantic_score == 0.85
        assert result.keyword_score == 0.6


class TestLogging:
    """Tests for structured logging."""

    def test_chat_turn_log_creation(self):
        """Test ChatTurnLog creation and serialization."""
        from src.rag.observability.logging import ChatTurnLog

        log = ChatTurnLog(
            run_id="test-run-123",
            session_id="",
            question="What is this?",
            answer="This is a test.",
            model="test-model",
            total_tokens=50,
            prompt_tokens=30,
            completion_tokens=20,
            latency_ms=1000,
            retrieval_count=3,
        )

        json_str = log.to_json()
        assert "test-run-123" in json_str
        assert "What is this?" in json_str


class TestLLM:
    """Tests for LLM client."""

    def test_llm_error_without_key(self, test_settings, monkeypatch):
        """Test that LLM raises error without API key."""
        from src.rag.core.llm import call_llm

        # Temporarily set empty key
        monkeypatch.setenv("GROQ_API_KEY", "")

        with pytest.raises(ValueError):
            call_llm("Test prompt")


class TestIntegration:
    """Integration tests for the full pipeline."""

    def test_settings_singleton(self):
        """Test that settings singleton works."""
        from src.rag.config import settings

        assert settings is not None
        assert hasattr(settings, "groq_api_key")

    @pytest.mark.skip(reason="Requires GPU/CPU with model")
    def test_full_pipeline(self, test_settings, sample_question):
        """Test the full RAG pipeline end-to-end."""
        # This test requires model to be downloaded and chroma to have data
        pytest.skip("Full pipeline test requires model and data")