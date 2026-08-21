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


class RateLimitError(LLMCallError):
    """LiteLLM/provider returned a rate-limit signal (HTTP 429 or 5xx
    upstream 'rate limit' message). Smart-routing callers should skip
    retry-same-model and rotate to the next model in the pool.
    """


def _looks_like_rate_limit(status_code: int, body_text: str) -> bool:
    if status_code == 429:
        return True
    lower = body_text.lower()
    return "rate limit" in lower or "rate_limit" in lower or "too many requests" in lower


def call_litellm(
    model: str,
    messages: list[dict[str, Any]],
    timeout_s: float,
    max_tokens: int | None = None,
) -> tuple[str, dict[str, Any], float]:
    """Returns (raw_content_text, usage_dict, wall_time_seconds).

    Raises RateLimitError when the provider signals a rate limit (so the
    caller can rotate to the next model in the pool immediately rather
    than sleeping+retrying the same rate-limited model). Raises
    LLMCallError on any other transport/HTTP failure. Makes exactly one
    call attempt — retry/rotate is decide()'s job.
    """
    url = f"{settings.LITELLM_BASE_URL.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if settings.LITELLM_API_KEY:
        headers["Authorization"] = f"Bearer {settings.LITELLM_API_KEY}"
    payload: dict[str, Any] = {"model": model, "messages": messages, "temperature": 0}
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    start = time.monotonic()
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(url, json=payload, headers=headers)
            if _looks_like_rate_limit(resp.status_code, resp.text or ""):
                raise RateLimitError(
                    f"LiteLLM rate-limited model={model!r} status={resp.status_code}"
                )
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as exc:
        # After raise_for_status already ran the rate-limit check, this
        # branch handles other 4xx/5xx uniformly.
        raise LLMCallError(f"LiteLLM call failed for model={model!r}: {exc}") from exc
    except httpx.HTTPError as exc:
        raise LLMCallError(f"LiteLLM call failed for model={model!r}: {exc}") from exc
    wall_time_s = time.monotonic() - start

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMCallError(f"Malformed LiteLLM response for model={model!r}: {data!r}") from exc

    if not content:
        raise LLMCallError(
            f"Empty content from model={model!r} "
            f"(finish_reason={data['choices'][0].get('finish_reason')!r})"
        )

    usage = data.get("usage", {}) or {}
    return content, usage, wall_time_s
