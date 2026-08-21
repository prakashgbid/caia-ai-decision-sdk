"""The public decide() entrypoint — the only function most callers need.

Code owns the control flow end-to-end: registry lookup, circuit-breaker
check, cost-cap check, retry-with-backoff, JSON-schema validation, audit
publish, and fallback. The LLM is a pure function-style leaf: structured
prompt+context in, structured validated response out. decide() only raises
DecisionError when there is truly no fallback available — otherwise it
always returns a validated Pydantic instance.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .audit import publish_decision_audit
from .client import LLMCallError, call_litellm
from .config import settings
from .cost_cap import is_over_budget
from .prompt_loader import build_messages
from .registry import DecisionSpec, get_spec
from .reliability import circuit_breaker

logger = logging.getLogger("caia_ai_decision.decide")

T = TypeVar("T", bound=BaseModel)


class DecisionError(Exception):
    """Raised only when the LLM call ultimately failed (or was skipped by
    the circuit breaker / cost cap) AND no fallback — caller-supplied or
    registry default — was available."""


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
    spec: DecisionSpec, context: dict[str, Any], out_schema: type[T], timeout_s: float,
    max_tokens: int | None = None,
) -> tuple[T, dict[str, Any], float]:
    messages = build_messages(spec.prompt_template, context)
    raw_text, usage, wall_time_s = call_litellm(spec.model, messages, timeout_s, max_tokens)
    try:
        payload = _extract_json(raw_text)
        instance = out_schema.model_validate(payload)
    except (ValidationError, json.JSONDecodeError, ParseError) as exc:
        raise ParseError(str(exc)) from exc
    return instance, usage, wall_time_s


def _estimate_cost(model: str, usage: dict[str, Any]) -> float:
    # Best-effort local estimate for the audit record; caia-token-tracker
    # (which ingests this same Kafka topic) is the authoritative ledger.
    rates = {
        "claude-haiku": (0.80, 4.00),
        "claude-sonnet": (3.00, 15.00),
        "claude-opus": (15.00, 75.00),
    }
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
    logger.warning("caia_ai_decision: %s for %s, using fallback without calling LLM", reason, decision_type)
    if fallback_instance is None:
        raise DecisionError(f"{reason} for {decision_type!r} and no fallback provided")
    publish_decision_audit(
        decision_type=decision_type,
        model=spec.model,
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
    """Call an LLM as a function-style decision leaf. Always returns a
    validated instance of the decision's schema (never raw text), unless no
    fallback is available anywhere, in which case DecisionError is raised."""
    spec = get_spec(decision_type)
    out_schema = schema or spec.schema
    timeout_s = timeout if timeout is not None else settings.DEFAULT_TIMEOUT_S
    retries = max_retries if max_retries is not None else settings.MAX_RETRIES

    fallback_instance = _resolve_fallback(spec, out_schema, fallback)

    if circuit_breaker.is_open(decision_type):
        return _short_circuit(decision_type, spec, fallback_instance, "circuit breaker OPEN")

    if is_over_budget():
        return _short_circuit(decision_type, spec, fallback_instance, "global cost cap exceeded")

    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            instance, usage, wall_time_s = _call_once(spec, context, out_schema, timeout_s, max_tokens)
            circuit_breaker.record(decision_type, success=True)
            cost_usd = _estimate_cost(spec.model, usage)
            publish_decision_audit(
                decision_type=decision_type,
                model=spec.model,
                tokens=usage,
                cost_usd=cost_usd,
                response=instance.model_dump(),
                wall_time_s=wall_time_s,
                used_fallback=False,
            )
            return instance
        except Exception as exc:  # noqa: BLE001 - any LLM/parse/transport failure must
            # degrade to retry/fallback, never crash the caller. LLMCallError and
            # ParseError are the expected cases; anything else (e.g. a provider-side
            # surprise) is treated the same way on purpose.
            last_exc = exc
            circuit_breaker.record(decision_type, success=False)
            wait_s = min(2 ** (attempt - 1), 8)
            logger.warning(
                "caia_ai_decision: attempt %d/%d failed for %s (%s)%s",
                attempt,
                retries,
                decision_type,
                exc,
                f", retrying in {wait_s}s" if attempt < retries else "",
            )
            if attempt < retries:
                time.sleep(wait_s)

    logger.error(
        "caia_ai_decision: all %d attempts failed for %s (%s), using fallback",
        retries,
        decision_type,
        last_exc,
    )
    if fallback_instance is None:
        raise DecisionError(
            f"{decision_type!r} failed {retries}x and no fallback provided"
        ) from last_exc
    publish_decision_audit(
        decision_type=decision_type,
        model=spec.model,
        tokens={},
        cost_usd=0.0,
        response=fallback_instance.model_dump(),
        wall_time_s=0.0,
        used_fallback=True,
    )
    return fallback_instance
