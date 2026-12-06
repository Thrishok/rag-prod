"""Groq API client — text answers + vision descriptions."""

from __future__ import annotations

import base64
import time
from typing import Any, Dict, Optional

import requests

from config import settings

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MIME_TYPES = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "gif": "image/gif",
    "webp": "image/webp",
}


def _headers() -> Dict[str, str]:
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY is not set in .env")
    return {"Authorization": f"Bearer {settings.groq_api_key}"}


def chat(
    prompt: str,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    timeout: int = 120,
) -> Dict[str, Any]:
    """Send a text prompt and return answer, usage, and latency."""
    start = time.time()
    payload = {
        "model": model or settings.groq_model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": settings.temperature if temperature is None else temperature,
        "max_tokens": settings.max_tokens if max_tokens is None else max_tokens,
        "stream": False,
    }

    response = requests.post(
        GROQ_URL,
        json=payload,
        headers=_headers(),
        timeout=timeout,
    )
    latency_ms = int((time.time() - start) * 1000)

    if response.status_code != 200:
        raise RuntimeError(f"Groq API {response.status_code}: {response.text}")

    data = response.json()
    choices = data.get("choices", [])
    if not choices:
        raise RuntimeError("Groq returned no choices")

    usage = data.get("usage", {})
    return {
        "answer": choices[0].get("message", {}).get("content", ""),
        "usage": {
            "prompt": usage.get("prompt_tokens", 0),
            "completion": usage.get("completion_tokens", 0),
            "total": usage.get("total_tokens", 0),
        },
        "latency_ms": latency_ms,
    }


def describe_image(
    image_bytes: bytes,
    image_format: str,
    model: Optional[str] = None,
    max_retries: int = 3,
) -> str:
    """Ask the vision model to describe an image."""
    mime = MIME_TYPES.get(image_format.lower(), "image/jpeg")
    encoded = base64.b64encode(image_bytes).decode("utf-8")

    payload = {
        "model": model or settings.vision_model_name,
        "messages": [
            {
                "role": "system",
                "content": "Analyze images briefly without losing important information.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image in detail."},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{encoded}"},
                    },
                ],
            },
        ],
        "temperature": 0.0,
        "max_tokens": 500,
    }

    last_error: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            response = requests.post(
                GROQ_URL,
                json=payload,
                headers=_headers(),
                timeout=120,
            )
            if response.status_code == 200:
                return response.json()["choices"][0]["message"]["content"]
            if response.status_code in (429, 503) and attempt < max_retries - 1:
                wait = 15 * (attempt + 1)
                print(f"  Vision rate limited ({response.status_code}); waiting {wait}s...")
                time.sleep(wait)
                continue
            raise RuntimeError(f"Groq vision API {response.status_code}: {response.text}")
        except requests.exceptions.RequestException as exc:
            last_error = exc
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))
                continue
            raise

    raise RuntimeError(f"Vision request failed: {last_error}")
