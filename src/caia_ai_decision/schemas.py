"""Pydantic output schemas for the starter registered decisions.

Every decision_type in registry.py maps to exactly one of these. Extend
this module (and registry.py + prompts/) together when adding a new
decision — never let a caller pass an ad-hoc schema for a *registered*
decision_type; per-call `schema=` overrides are for one-off/experimental
decisions only.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TicketClassification(BaseModel):
    sf_id: str
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


class RouteFailure(BaseModel):
    action: Literal["retry", "escalate", "abandon"]
    reason: str


class SummarizeChange(BaseModel):
    summary: str


class PrMergeability(BaseModel):
    decision: Literal["approve", "reject", "needs_review"]
    concerns: list[str] = Field(default_factory=list)


class GenerateTestCase(BaseModel):
    code: str
    description: str
