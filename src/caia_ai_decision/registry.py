"""The named-decision registry.

Each entry binds a decision_type to: a Pydantic output schema, a model tier
(per model-routing-by-complexity), a versioned Jinja prompt template under
prompts/, and a code-defined default fallback. decide() looks decisions up
here unless the caller passes explicit schema=/fallback= overrides.
"""
from __future__ import annotations

from dataclasses import dataclass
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
    model: str
    prompt_template: str
    default_fallback: dict[str, Any] | None


REGISTRY: dict[str, DecisionSpec] = {}


def register_decision(spec: DecisionSpec) -> None:
    """Register (or overwrite) a decision_type. Safe to call at import time
    from a consuming service to add app-specific decisions without forking
    this package."""
    REGISTRY[spec.decision_type] = spec


def get_spec(decision_type: str) -> DecisionSpec:
    try:
        return REGISTRY[decision_type]
    except KeyError as exc:
        raise UnknownDecisionType(
            f"{decision_type!r} is not registered. Call register_decision(...) "
            "first, or pass schema= explicitly to decide()."
        ) from exc


register_decision(
    DecisionSpec(
        decision_type="classify_ticket",
        schema=TicketClassification,
        model="claude-sonnet",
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
        model="claude-haiku",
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
        model="claude-haiku",
        prompt_template="summarize_change.jinja",
        default_fallback={"summary": "(summary unavailable — LLM call failed 3x)"},
    )
)

register_decision(
    DecisionSpec(
        decision_type="is_pr_mergeable",
        schema=PrMergeability,
        model="claude-opus",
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
        model="claude-sonnet",
        prompt_template="generate_test_case.jinja",
        default_fallback={"code": "", "description": "fallback: test generation unavailable"},
    )
)
