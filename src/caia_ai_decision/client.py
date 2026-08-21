"""The single place this SDK talks to an LLM: the LiteLLM proxy, over its
OpenAI-compatible /chat/completions endpoint. Never call Anthropic or
OpenRouter directly from here — LiteLLM owns provider routing per
e1-hybrid-stack.
"""
from __future__ import annotations

import time
from typing import Any

import httpx

from .config import settings


class LLMCallError(Exception):
    """Wraps any transport/HTTP failure talking to the LiteLLM proxy."""


def call_litellm(
    model: str, messages: list[dict[str, Any]], timeout_s: float
) -> tuple[str, dict[str, Any], float]:
    """Returns (raw_content_text, usage_dict, wall_time_seconds).

    Raises LLMCallError on any transport/HTTP failure. Callers (decide.py)
    are responsible for retry/fallback — this function makes exactly one
    call attempt.
    """
    url = f"{settings.LITELLM_BASE_URL.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if settings.LITELLM_API_KEY:
        headers["Authorization"] = f"Bearer {settings.LITELLM_API_KEY}"
    payload = {"model": model, "messages": messages, "temperature": 0}

    start = time.monotonic()
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        raise LLMCallError(f"LiteLLM call failed for model={model!r}: {exc}") from exc
    wall_time_s = time.monotonic() - start

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMCallError(f"Malformed LiteLLM response for model={model!r}: {data!r}") from exc

    usage = data.get("usage", {}) or {}
    return content, usage, wall_time_s
