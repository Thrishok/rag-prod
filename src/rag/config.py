"""Configuration via Pydantic Settings — environment-driven, no hard-coded secrets.

FREE TIER: All values read from .env. Works locally and on Hugging Face Spaces.
"""

from pydantic import PostgresDsn, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal, Optional


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- App ---
    app_name: str = "rag-production-free"
    debug: bool = False

    # --- Paths ---
    chroma_path: str = "./chroma_data"  # Local path; on HF Spaces use /tmp/chroma
    log_dir: str = "./logs"#"/app/logs"  # Log directory for structured logs

    # --- Groq LLM (free tier) ---
    groq_api_key: str  # MUST be set — from console.groq.com/keys
    groq_model_name: str = "llama-3.1-70b-versatile"  # or "mixtral-8x7b-32768"

    # --- Embeddings (local HF, 0 cost) ---
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # --- Chroma DB ---
    chroma_collection_name: str = "rag_chunks"

    # --- Retrieval ---
    top_k: int = 5
    reranker_enabled: bool = True

    # --- LLM Generation ---
    max_tokens: int = 1024
    temperature: float = 0.0

    def __init__(self, **data):
        super().__init__(**data)
        # Note: groq_api_key validation happens at runtime when needed
        # This allows importing settings without requiring the key immediately

# Singleton instance — import as `from src.rag.config import settings`
settings = Settings()


def get_settings() -> Settings:
    return settings
