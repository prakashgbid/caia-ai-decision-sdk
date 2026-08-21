"""Global $/hr cost-cap check against caia-token-tracker.

Fails OPEN by default: if the tracker is unreachable, decide() proceeds
with the LLM call rather than treating a tracker outage as a platform-wide
LLM outage. Set CAIA_COST_CAP_FAIL_OPEN=false for services that need the
opposite (fail closed) behavior.
"""
from __future__ import annotations

import logging

import httpx

from .config import settings

logger = logging.getLogger("caia_ai_decision.cost_cap")


def is_over_budget() -> bool:
    try:
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(f"{settings.TOKEN_TRACKER_URL.rstrip('/')}/budget/status")
            resp.raise_for_status()
            data = resp.json()
            return bool(data.get("over_cap", False))
    except Exception as exc:  # noqa: BLE001 - any failure just falls through to the policy below
        logger.warning(
            "caia_ai_decision: cost-cap check failed (%s); fail_open=%s",
            exc,
            settings.COST_CAP_FAIL_OPEN,
        )
        return not settings.COST_CAP_FAIL_OPEN
