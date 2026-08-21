import pytest


@pytest.fixture(autouse=True)
def _no_network_side_effects(monkeypatch):
    """Keep tests hermetic: never attempt a real Kafka connection, and never
    let the cost-cap HTTP check hit a real (absent) token-tracker."""
    import importlib

    audit_mod = importlib.import_module("caia_ai_decision.audit")
    decide_mod = importlib.import_module("caia_ai_decision.decide")

    monkeypatch.setattr(audit_mod, "AIOKafkaProducer", None, raising=False)
    monkeypatch.setattr(decide_mod, "is_over_budget", lambda: False)
    yield


@pytest.fixture(autouse=True)
def _reset_circuit_breaker():
    from caia_ai_decision.reliability import _memory_window

    _memory_window._data.clear()
    yield
    _memory_window._data.clear()
