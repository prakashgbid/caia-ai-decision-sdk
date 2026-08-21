"""The named-decision registry.

Each entry binds a decision_type to: a Pydantic output schema, a *model
pool* (list of LiteLLM model names tried in priority order), a versioned
Jinja prompt template under prompts/, and a code-defined default
fallback. decide() looks decisions up here unless the caller passes
explicit schema=/fallback= overrides.

v0.3.0 introduces model *pools* for smart-routing: on a 429 / rate-limit
error, decide() rotates to the next model in `models` immediately (no
sleep+retry-same-model). The legacy `model` field remains for backward
compatibility — if provided without `models`, it becomes a one-element
pool. Model-tier semantics (haiku/sonnet/opus) still apply per
model-routing-by-complexity: put your best-fit model first, then cheaper
or free-tier fallbacks after it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .schemas import (
    GenerateTestCase,
    PrMergeability,
    RouteFailure,
    SummarizeChange,
    TicketClassification,
)


class UnknownDecisionType(Exception):
    """Raised when decide() is called with a decision_type that was never
    registered and no schema= override was supplied."""


@dataclass(frozen=True)
class DecisionSpec:
    decision_type: str
    schema: type
    prompt_template: str
    default_fallback: dict[str, Any] | None
    # v0.3.0: prefer `models` (ordered pool). `model` retained for
    # back-compat with 0.2.x callers.
    models: tuple[str, ...] = ()
    model: str = ""

    def resolved_models(self) -> tuple[str, ...]:
        """The pool decide() actually iterates. Prefer `models`; fall
        back to a single-element pool of `model` when only the legacy
        field is set. Raises ValueError if neither is set."""
        if self.models:
            return self.models
        if self.model:
            return (self.model,)
        raise ValueError(
            f"DecisionSpec {self.decision_type!r} has no models — "
            "set either `models=(...)` or the legacy `model=` field."
        )


REGISTRY: dict[str, DecisionSpec] = {}


def register_decision(spec: DecisionSpec) -> None:
    """Register (or overwrite) a decision_type. Safe to call at import
    time from a consuming service to add app-specific decisions without
    forking this package."""
    REGISTRY[spec.decision_type] = spec


def get_spec(decision_type: str) -> DecisionSpec:
    try:
        return REGISTRY[decision_type]
    except KeyError as exc:
        raise UnknownDecisionType(
            f"{decision_type!r} is not registered. Call register_decision(...) "
            "first, or pass schema= explicitly to decide()."
        ) from exc


# ------------------------------------------------------------------
# Baseline registrations. These all use single-element pools today —
# consuming services (slice, orchestrator, dispatch) can call
# register_decision() with their own multi-model pools without forking.
# ------------------------------------------------------------------

register_decision(
    DecisionSpec(
        decision_type="classify_ticket",
        schema=TicketClassification,
        models=("claude-sonnet",),
        prompt_template="classify_ticket.jinja",
        default_fallback={
            "sf_id": "SF-00",
            "confidence": 0.0,
            "reasoning": "fallback: LLM unavailable, defaulted to kernel triage (SF-00)",
        },
    )
)

register_decision(
    DecisionSpec(
        decision_type="route_failure",
        schema=RouteFailure,
        models=("claude-haiku",),
        prompt_template="route_failure.jinja",
        default_fallback={
            "action": "escalate",
            "reason": "fallback: LLM unavailable, escalating conservatively",
        },
    )
)

register_decision(
    DecisionSpec(
        decision_type="summarize_change",
        schema=SummarizeChange,
        models=("claude-haiku",),
        prompt_template="summarize_change.jinja",
        default_fallback={"summary": "(summary unavailable — LLM call failed 3x)"},
    )
)

register_decision(
    DecisionSpec(
        decision_type="is_pr_mergeable",
        schema=PrMergeability,
        models=("claude-opus",),
        prompt_template="is_pr_mergeable.jinja",
        default_fallback={
            "decision": "needs_review",
            "concerns": ["LLM unavailable — routed to manual review queue"],
        },
    )
)

register_decision(
    DecisionSpec(
        decision_type="generate_test_case",
        schema=GenerateTestCase,
        models=("claude-sonnet",),
        prompt_template="generate_test_case.jinja",
        default_fallback={"code": "", "description": "fallback: test generation unavailable"},
    )
)
