"""RAG package — free-tier production RAG application."""

from .config import settings, Settings, get_settings
from .main import app

__all__ = ["settings", "Settings", "get_settings", "app"]
__version__ = "0.1.0"