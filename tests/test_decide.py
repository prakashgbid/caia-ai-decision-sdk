import json

import pytest

import importlib

decide_api = importlib.import_module("caia_ai_decision.decide")
from caia_ai_decision.decide import DecisionError, decide
from caia_ai_decision.registry import REGISTRY, DecisionSpec, UnknownDecisionType, register_decision
from caia_ai_decision.reliability import circuit_breaker
from caia_ai_decision.schemas import (
    GenerateTestCase,
    PrMergeability,
    RouteFailure,
    SummarizeChange,
    TicketClassification,
)


def _mock_llm(monkeypatch, side_effect):
    """side_effect: list of dict (-> JSON success) or Exception, consumed in
    order across successive calls (last entry repeats once exhausted)."""
    calls = {"n": 0}

    def fake_call_litellm(model, messages, timeout_s):
        i = calls["n"]
        calls["n"] += 1
        item = side_effect[min(i, len(side_effect) - 1)]
        if isinstance(item, Exception):
            raise item
        return json.dumps(item), {"prompt_tokens": 10, "completion_tokens": 5}, 0.1

    monkeypatch.setattr(decide_api, "call_litellm", fake_call_litellm)
    return calls


# ---- one happy path per registered decision (5) --------------------------


def test_classify_ticket_happy_path(monkeypatch):
    _mock_llm(monkeypatch, [{"sf_id": "SF-42", "confidence": 0.9, "reasoning": "matches SF-42 pattern"}])
    result = decide("classify_ticket", {"ticket": {"title": "fix login bug"}})
    assert isinstance(result, TicketClassification)
    assert result.sf_id == "SF-42"
    assert 0.0 <= result.confidence <= 1.0


def test_route_failure_happy_path(monkeypatch):
    _mock_llm(monkeypatch, [{"action": "retry", "reason": "timeout, transient"}])
    result = decide("route_failure", {"error": "timeout"})
    assert isinstance(result, RouteFailure)
    assert result.action == "retry"


def test_summarize_change_happy_path(monkeypatch):
    _mock_llm(monkeypatch, [{"summary": "Adds retry logic to the LLM client."}])
    result = decide("summarize_change", {"diff": "+ retry logic"})
    assert isinstance(result, SummarizeChange)
    assert "retry" in result.summary.lower()


def test_is_pr_mergeable_happy_path(monkeypatch):
    _mock_llm(monkeypatch, [{"decision": "approve", "concerns": []}])
    result = decide("is_pr_mergeable", {"pr": {"ci": "green"}})
    assert isinstance(result, PrMergeability)
    assert result.decision == "approve"
    assert result.concerns == []


def test_generate_test_case_happy_path(monkeypatch):
    _mock_llm(monkeypatch, [{"code": "def test_x(): assert True", "description": "smoke test"}])
    result = decide("generate_test_case", {"function": "def x(): return True"})
    assert isinstance(result, GenerateTestCase)
    assert "def test_x" in result.code


# ---- retry ----------------------------------------------------------------


def test_retry_then_success(monkeypatch):
    calls = _mock_llm(
        monkeypatch,
        [Exception("boom"), Exception("boom again"), {"summary": "ok on third try"}],
    )
    result = decide("summarize_change", {"diff": "x"})
    assert result.summary == "ok on third try"
    assert calls["n"] == 3


# ---- fallback ---------------------------------------------------------------


def test_fallback_after_max_retries_explicit_fallback(monkeypatch):
    _mock_llm(monkeypatch, [Exception("always fails")])
    fallback = SummarizeChange(summary="explicit fallback used")
    result = decide("summarize_change", {"diff": "x"}, fallback=fallback)
    assert result.summary == "explicit fallback used"


def test_fallback_uses_registry_default_when_none_supplied(monkeypatch):
    _mock_llm(monkeypatch, [Exception("always fails")])
    result = decide("route_failure", {"error": "mystery"})
    assert isinstance(result, RouteFailure)
    assert result.action == "escalate"  # registry default is the conservative choice


def test_raises_decision_error_when_no_fallback_available(monkeypatch):
    register_decision(
        DecisionSpec(
            decision_type="_test_no_fallback",
            schema=SummarizeChange,
            model="claude-haiku",
            prompt_template="summarize_change.jinja",
            default_fallback=None,
        )
    )
    try:
        _mock_llm(monkeypatch, [Exception("always fails")])
        with pytest.raises(DecisionError):
            decide("_test_no_fallback", {"x": 1})
    finally:
        del REGISTRY["_test_no_fallback"]


# ---- circuit breaker --------------------------------------------------------


def test_circuit_breaker_short_circuits_without_calling_llm(monkeypatch):
    for _ in range(10):
        circuit_breaker.record("summarize_change", success=False)
    calls = _mock_llm(monkeypatch, [{"summary": "should not be reached"}])
    result = decide("summarize_change", {"diff": "x"})
    assert calls["n"] == 0  # circuit open -> LLM never called
    assert result.summary != "should not be reached"


# ---- cost cap ---------------------------------------------------------------


def test_cost_cap_blocks_call_and_uses_fallback(monkeypatch):
    monkeypatch.setattr(decide_api, "is_over_budget", lambda: True)
    calls = _mock_llm(monkeypatch, [{"summary": "should not be reached"}])
    result = decide("summarize_change", {"diff": "x"})
    assert calls["n"] == 0
    assert isinstance(result, SummarizeChange)


# ---- unknown decision -------------------------------------------------------


def test_unknown_decision_type_raises():
    with pytest.raises(UnknownDecisionType):
        decide("does_not_exist", {})
