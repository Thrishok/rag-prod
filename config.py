"""Application configuration, loaded from .env.

All settings live here so the rest of the app never calls os.getenv directly.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Groq ---
    groq_api_key: str = ""
    groq_model_name: str = "openai/gpt-oss-120b"
    vision_model_name: str = "qwen/qwen3.8-27b"

    # --- Embeddings (local) ---
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # --- Vector store (Pinecone) ---
    pinecone_api_key: str = ""
    pinecone_index_name: str = "rag-chunks"

    # --- Storage ---
    log_dir: str = "./logs"
    extracted_dir: str = "./extracted_content"

    # --- Extraction ---
    enable_ocr: bool = True
    enable_tables: bool = True
    enable_vision: bool = True
    ocr_dpi: int = 200
    min_text_chars: int = 50

    # --- Chunking / retrieval ---
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5

    # --- Generation ---
    max_tokens: int = 1024
    temperature: float = 0.0

    # --- Gradio ---
    # Default binds to 0.0.0.0 for cloud hosting; .env overrides it to
    # 127.0.0.1 for local use.
    gradio_server_name: str = "0.0.0.0"
    gradio_server_port: int = 7860

    @field_validator("log_dir", "extracted_dir", mode="after")
    @classmethod
    def _resolve_path(cls, value: str) -> str:
        path = Path(value)
        return str(path if path.is_absolute() else BASE_DIR / path)


settings = Settings()
