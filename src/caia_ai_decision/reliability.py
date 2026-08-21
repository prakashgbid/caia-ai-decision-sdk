"""Circuit breaker: sliding-window failure-rate tripwire per decision_type.

Backed by Redis (shared across every process/pod calling this SDK) when
reachable, so one service's outage trips the breaker platform-wide for that
decision_type. Degrades to a per-process in-memory window if Redis is down
— the breaker fails *open on availability* (keeps trying the LLM) rather
than silently going global-fallback-only just because Redis blipped.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from threading import Lock

from .config import settings

logger = logging.getLogger("caia_ai_decision.reliability")

try:
    import redis
except ImportError:  # pragma: no cover - redis is a declared dependency
    redis = None  # type: ignore[assignment]


class _InMemoryWindow:
    def __init__(self) -> None:
        self._data: dict[str, deque[tuple[float, bool]]] = {}
        self._lock = Lock()

    def _trim(self, dq: deque[tuple[float, bool]], now: float) -> None:
        cutoff = now - settings.CIRCUIT_BREAKER_WINDOW_S
        while dq and dq[0][0] < cutoff:
            dq.popleft()

    def record(self, key: str, success: bool, now: float) -> None:
        with self._lock:
            dq = self._data.setdefault(key, deque())
            dq.append((now, success))
            self._trim(dq, now)

    def failure_rate(self, key: str, now: float) -> tuple[float, int]:
        with self._lock:
            dq = self._data.get(key, deque())
            self._trim(dq, now)
            total = len(dq)
            if total == 0:
                return 0.0, 0
            failures = sum(1 for _, ok in dq if not ok)
            return failures / total, total


_memory_window = _InMemoryWindow()

_redis_client = None
if redis is not None:
    try:
        _redis_client = redis.Redis.from_url(
            settings.REDIS_URL, socket_connect_timeout=1, socket_timeout=1
        )
        _redis_client.ping()
    except Exception:  # noqa: BLE001 - any redis failure just disables the shared backend
        logger.warning(
            "caia_ai_decision: Redis unavailable for circuit breaker; "
            "falling back to a per-process in-memory window."
        )
        _redis_client = None


class CircuitBreaker:
    def record(self, decision_type: str, success: bool) -> None:
        now = time.time()
        if _redis_client is not None:
            try:
                total_key = f"caia:ai-decision:cb:{decision_type}:total"
                fail_key = f"caia:ai-decision:cb:{decision_type}:fail"
                member = f"{now}:{time.monotonic_ns()}"
                pipe = _redis_client.pipeline()
                pipe.zadd(total_key, {member: now})
                pipe.zremrangebyscore(total_key, 0, now - settings.CIRCUIT_BREAKER_WINDOW_S)
                pipe.expire(total_key, settings.CIRCUIT_BREAKER_WINDOW_S * 2)
                if not success:
                    pipe.zadd(fail_key, {member: now})
                    pipe.zremrangebyscore(fail_key, 0, now - settings.CIRCUIT_BREAKER_WINDOW_S)
                    pipe.expire(fail_key, settings.CIRCUIT_BREAKER_WINDOW_S * 2)
                pipe.execute()
                return
            except Exception:  # noqa: BLE001
                logger.warning(
                    "caia_ai_decision: Redis write failed, recording %s in-process this call",
                    decision_type,
                )
        _memory_window.record(decision_type, success, now)

    def is_open(self, decision_type: str) -> bool:
        """True => circuit open => decide() should skip the LLM call and
        use the fallback directly."""
        now = time.time()
        if _redis_client is not None:
            try:
                total_key = f"caia:ai-decision:cb:{decision_type}:total"
                fail_key = f"caia:ai-decision:cb:{decision_type}:fail"
                _redis_client.zremrangebyscore(total_key, 0, now - settings.CIRCUIT_BREAKER_WINDOW_S)
                _redis_client.zremrangebyscore(fail_key, 0, now - settings.CIRCUIT_BREAKER_WINDOW_S)
                total = _redis_client.zcard(total_key)
                if total < settings.CIRCUIT_BREAKER_MIN_CALLS:
                    return False
                failures = _redis_client.zcard(fail_key)
                return (failures / total) > settings.CIRCUIT_BREAKER_THRESHOLD
            except Exception:  # noqa: BLE001
                logger.warning(
                    "caia_ai_decision: Redis read failed, using in-process breaker for %s",
                    decision_type,
                )
        rate, total = _memory_window.failure_rate(decision_type, now)
        if total < settings.CIRCUIT_BREAKER_MIN_CALLS:
            return False
        return rate > settings.CIRCUIT_BREAKER_THRESHOLD


circuit_breaker = CircuitBreaker()
