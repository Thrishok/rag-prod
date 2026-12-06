"""Groq LLM client — free tier wrapper.

FREE TIER: Uses Groq's free tier inference (llama-3.1-70b-versatile, mixtral-8x7b).
Returns: (answer_text, token_usage_dict, latency_ms)
"""

from __future__ import annotations

import time
import logging
from typing import Any, Dict, Tuple

import requests

from ..config import settings

logger = logging.getLogger(__name__)


def call_groq(
    prompt: str,
    model: str = "llama-3.1-70b-versatile",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout: int = 30,
) -> Tuple[Dict[str, Any], Dict[str, int], int]:
    """Call Groq LLM API.

    Returns:
        (response_dict, token_usage, latency_ms)
    response_dict has: "answer" key with the generated text
    token_usage: dict with "prompt", "completion", "total" keys
    latency_ms: round-trip milliseconds
    """
    start = time.time()
    api_key = settings.groq_api_key
    if not api_key:
        raise ValueError("GROQ_API_KEY not set in .env or environment")

    url = "https://api.groq.com/openai/v1/chat/completions"

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }

    try:
        response = requests.post(
            url,
            json=payload,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
        latency_ms = int((time.time() - start) * 1000)

        if response.status_code != 200:
            logger.error(f"Groq API error {response.status_code}: {response.text}")
            raise RuntimeError(
                f"Groq API returned {response.status_code}: {response.text}"
            )

        data = response.json()

        # Extract the assistant's answer
        choices = data.get("choices", [])
        if not choices:
            raise ValueError("No choices in Groq response")

        message = choices[0].get("message", {})
        answer = message.get("content", "")

        # Token usage from API
        usage = data.get("usage", {})
        token_usage = {
            "prompt": usage.get("prompt_tokens", 0),
            "completion": usage.get("completion_tokens", 0),
            "total": usage.get("total_tokens", 0),
        }

        response_dict = {
            "answer": answer,
            "model": model,
            "usage": usage,  # raw
        }
        return response_dict, token_usage, latency_ms

    except requests.exceptions.Timeout:
        logger.error(f"Groq API timeout after {timeout}s")
        raise
    except requests.exceptions.RequestException as e:
        logger.error(f"Groq API request error: {e}")
        raise


def call_llm(
    prompt: str,
    model: str = "llama-3.1-70b-versatile",
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> Tuple[str, Dict[str, int], int]:
    """Simple wrapper: just return answer + tokens + latency.

    Convenient for quick usage outside the graph.
    """
    result, tokens, latency = call_groq(
        prompt=prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return result["answer"], tokens, latency
