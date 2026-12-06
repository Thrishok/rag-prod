"""FastAPI application factory.

Usage:
    uvicorn src.rag.main:app --host 0.0.0.0 --port 8080

Or with reload for development:
    uvicorn src.rag.main:app --reload --port 8080
"""

from __future__ import annotations

import os
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .api.routes.chat import router as chat_router

# ------------------------------------------------------------------
# Logging setup
# ------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO if not settings.debug else logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# FastAPI app factory
# ------------------------------------------------------------------


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns:
        Configured FastAPI app instance.
    """
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="Free-tier RAG application: Chroma DB + Groq LLM + LangGraph",
        debug=settings.debug,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # --- CORS (allow all for demo; restrict in production) ---
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # For HF Spaces demo
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Routers ---
    app.include_router(chat_router, prefix="/api/v1", tags=["chat"])

    # --- Health check endpoint ---
    @app.get("/health", tags=["health"])
    async def health_check():
        """Health check endpoint for Kubernetes / Cloud Run / HF Spaces."""
        return {
            "status": "healthy",
            "version": "0.1.0",
            "service": settings.app_name,
        }

    # --- Root endpoint ---
    @app.get("/", tags=["root"])
    async def root():
        """Root endpoint."""
        return {
            "message": f"Welcome to {settings.app_name}",
            "endpoints": ["/api/v1/chat", "/health", "/docs"],
        }

    # --- Error handlers ---
    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception):
        """Generic exception handler."""
        logger.exception("Unhandled exception")
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error", "detail": str(exc)},
        )

    return app


# ------------------------------------------------------------------
# Create app instance (for uvicorn)
# ------------------------------------------------------------------

app = create_app()