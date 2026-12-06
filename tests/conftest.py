"""Pytest fixtures for the RAG application tests.

Provides test clients, mock data, and test dependencies.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag.config import Settings


@pytest.fixture
def test_settings() -> Settings:
    """Create test settings with test values."""
    return Settings(
        groq_api_key="test_key",
        chroma_path=":memory:",
        top_k=3,
        max_tokens=512,
        temperature=0.0,
    )


@pytest.fixture
def sample_question() -> str:
    """Sample question for testing."""
    return "What is Adobe's revenue?"


@pytest.fixture
def sample_answer() -> str:
    """Sample answer for testing."""
    return "Adobe's revenue was $17.9 billion in 2024."