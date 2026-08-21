"""The public decide() entrypoint — the only function most callers need.

Code owns the control flow end-to-end: registry lookup, circuit-breaker
check, cost-cap check, *smart model-pool rotation on rate-limits*,
retry-with-backoff, JSON-schema validation, audit publish, and fallback.
The LLM is a pure function-style leaf: structured prompt+context in,
structured validated response out. decide() only raises DecisionError
when there is truly no fallback available — otherwise it always returns
a validated Pydantic instance.

v0.3.0 smart-routing loop (per model in `spec.resolved_models()`):
  * if ModelBreaker says the model is cooling down, skip it
  * try the model once; on RateLimitError → rotate to next model
    immediately (no sleep+retry-same-model), and mark this model as a
    rate-limit hit for the shared ModelBreaker
  * on other LLMCallError/ParseError → retry same model with backoff
    up to MAX_RETRIES, then rotate to next model
  * on success → record decision-type breaker success, publish audit,
    return
When the whole pool is exhausted, drop to the registered fallback.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .audit import publish_decision_audit
from .client import LLMCallError, RateLimitError, call_litellm
from .config import settings
from .cost_cap import is_over_budget
from .prompt_loader import build_messages
from .registry import DecisionSpec, get_spec
from .reliability import circuit_breaker, model_breaker

logger = logging.getLogger("caia_ai_decision.decide")

T = TypeVar("T", bound=BaseModel)


class DecisionError(Exception):
    """Raised only when every model in the pool failed AND no fallback
    — caller-supplied or registry default — was available."""


class ParseError(Exception):
    """The LLM response could not be parsed into the target schema."""


def _extract_json(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ParseError(f"No JSON object found in LLM response: {raw_text!r}")
    return json.loads(text[start : end + 1])  # noqa: E203


def _call_once(
    model: str, spec: DecisionSpec, context: dict[str, Any],
    out_schema: type[T], timeout_s: float, max_tokens: int | None = None,
) -> tuple[T, dict[str, Any], float]:
    messages = build_messages(spec.prompt_template, context)
    raw_text, usage, wall_time_s = call_litellm(model, messages, timeout_s, max_tokens)
    try:
        payload = _extract_json(raw_text)
        instance = out_schema.model_validate(payload)
    except (ValidationError, json.JSONDecodeError, ParseError) as exc:
        raise ParseError(str(exc)) from exc
    return instance, usage, wall_time_s


def _estimate_cost(model: str, usage: dict[str, Any]) -> float:
    rates = {
        "claude-haiku": (0.80, 4.00),
        "claude-sonnet": (3.00, 15.00),
        "claude-opus": (15.00, 75.00),
    }
    # Any model whose name starts with "openrouter-...-free" is $0 by contract.
    if model.startswith("openrouter-") and model.endswith("-free"):
        per_m_in, per_m_out = (0.0, 0.0)
    else:
        per_m_in, per_m_out = rates.get(model, (3.00, 15.00))
    prompt_tokens = usage.get("prompt_tokens", 0) or 0
    completion_tokens = usage.get("completion_tokens", 0) or 0
    return round(
        (prompt_tokens / 1_000_000) * per_m_in + (completion_tokens / 1_000_000) * per_m_out, 6
    )


def _resolve_fallback(
    spec: DecisionSpec, out_schema: type[T], fallback: T | dict[str, Any] | None
) -> T | None:
    resolved = fallback if fallback is not None else spec.default_fallback
    if resolved is None:
        return None
    if isinstance(resolved, out_schema):
        return resolved
    return out_schema.model_validate(resolved)


def _short_circuit(
    decision_type: str, spec: DecisionSpec, fallback_instance: T | None, reason: str
) -> T:
    logger.warning(
        "caia_ai_decision: %s for %s, using fallback without calling LLM",
        reason, decision_type,
    )
    if fallback_instance is None:
        raise DecisionError(f"{reason} for {decision_type!r} and no fallback provided")
    publish_decision_audit(
        decision_type=decision_type,
        model=spec.resolved_models()[0] if (spec.models or spec.model) else "unknown",
        tokens={},
        cost_usd=0.0,
        response=fallback_instance.model_dump(),
        wall_time_s=0.0,
        used_fallback=True,
    )
    return fallback_instance


def decide(
    decision_type: str,
    context: dict[str, Any],
    schema: type[T] | None = None,
    fallback: T | dict[str, Any] | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
    max_tokens: int | None = None,
) -> T:
    """Call an LLM as a function-style decision leaf. v0.3.0 iterates
    through the decision's model pool, rotating on rate-limits and
    honoring per-model cooldowns from ModelBreaker. Always returns a
    validated instance of the decision's schema (never raw text), unless
    every model failed and no fallback is available — then DecisionError.
    """
    spec = get_spec(decision_type)
    out_schema = schema or spec.schema
    timeout_s = timeout if timeout is not None else settings.DEFAULT_TIMEOUT_S
    retries = max_retries if max_retries is not None else settings.MAX_RETRIES

    fallback_instance = _resolve_fallback(spec, out_schema, fallback)

    if circuit_breaker.is_open(decision_type):
        return _short_circuit(decision_type, spec, fallback_instance, "circuit breaker OPEN")

    if is_over_budget():
        return _short_circuit(decision_type, spec, fallback_instance, "global cost cap exceeded")

    pool = spec.resolved_models()
    last_exc: Exception | None = None

    for pool_idx, model in enumerate(pool):
        if model_breaker.is_cooling_down(model):
            logger.info(
                "caia_ai_decision: skipping model %s for %s (ModelBreaker cooling down)",
                model, decision_type,
            )
            continue

        for attempt in range(1, retries + 1):
            try:
                instance, usage, wall_time_s = _call_once(
                    model, spec, context, out_schema, timeout_s, max_tokens,
                )
                circuit_breaker.record(decision_type, success=True)
                cost_usd = _estimate_cost(model, usage)
                publish_decision_audit(
                    decision_type=decision_type,
                    model=model,
                    tokens=usage,
                    cost_usd=cost_usd,
                    response=instance.model_dump(),
                    wall_time_s=wall_time_s,
                    used_fallback=False,
                )
                return instance
            except RateLimitError as exc:
                # Rotate immediately — no sleep, no retry on same model.
                last_exc = exc
                circuit_breaker.record(decision_type, success=False)
                model_breaker.record_ratelimit(model)
                logger.info(
                    "caia_ai_decision: rate-limit on model %s for %s "
                    "(pool position %d/%d) — rotating to next model",
                    model, decision_type, pool_idx + 1, len(pool),
                )
                break  # break attempts loop → outer loop advances to next model
            except Exception as exc:  # noqa: BLE001 - any other LLM/parse/transport failure
                last_exc = exc
                circuit_breaker.record(decision_type, success=False)
                wait_s = min(2 ** (attempt - 1), 8)
                logger.warning(
                    "caia_ai_decision: attempt %d/%d failed on model %s for %s (%s)%s",
                    attempt, retries, model, decision_type, exc,
                    f", retrying in {wait_s}s" if attempt < retries else " — will try next model",
                )
                if attempt < retries:
                    time.sleep(wait_s)
        # If we exhausted retries for this model, loop advances to next.

    logger.error(
        "caia_ai_decision: entire model pool %s failed for %s (last=%s), using fallback",
        list(pool), decision_type, last_exc,
    )
    if fallback_instance is None:
        raise DecisionError(
            f"{decision_type!r} failed across pool={list(pool)} and no fallback provided"
        ) from last_exc
    publish_decision_audit(
        decision_type=decision_type,
        model=pool[-1] if pool else "unknown",
        tokens={},
        cost_usd=0.0,
        response=fallback_instance.model_dump(),
        wall_time_s=0.0,
        used_fallback=True,
    )
    return fallback_instance
