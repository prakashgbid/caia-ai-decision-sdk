"""Circuit breakers for the AI-decision leaf.

Two independent tripwires:

1. `CircuitBreaker` (per decision_type, sliding-window failure-rate).
   When a decision's overall failure rate exceeds threshold, decide()
   short-circuits to the fallback without calling the LLM at all.

2. `ModelBreaker` (per model name, rate-limit-specific). Introduced in
   v0.3.0 for smart-routing. When a *single model* returns rate-limit
   errors N times inside a short window, we mark it unavailable for
   MODEL_BREAKER_COOLDOWN_S so decide()'s model-pool loop skips it and
   goes straight to the next model. This prevents all replicas from
   hammering the same rate-limited free-tier model at the same time.

Both are Redis-backed when reachable (shared across every process/pod
calling this SDK), and both degrade to a per-process in-memory window
if Redis is down — they fail *open on availability* (keep trying the
LLM) rather than silently going global-fallback-only just because Redis
blipped.
"""
from __future__ import annotations

import logging
import os
import time
from collections import deque
from threading import Lock

from .config import settings

logger = logging.getLogger("caia_ai_decision.reliability")

try:
    import redis
except ImportError:  # pragma: no cover - redis is a declared dependency
    redis = None  # type: ignore[assignment]


# ---------------------------------------------------------------------
# Shared Redis client (best-effort)
# ---------------------------------------------------------------------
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


# ---------------------------------------------------------------------
# Per-decision_type breaker (unchanged behaviour from 0.2.x)
# ---------------------------------------------------------------------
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


# ---------------------------------------------------------------------
# NEW in v0.3.0: per-model rate-limit breaker (for smart-routing).
# ---------------------------------------------------------------------
MODEL_BREAKER_WINDOW_S = int(os.getenv("CAIA_MODEL_BREAKER_WINDOW_S", "60"))
MODEL_BREAKER_THRESHOLD = int(os.getenv("CAIA_MODEL_BREAKER_THRESHOLD", "3"))
MODEL_BREAKER_COOLDOWN_S = int(os.getenv("CAIA_MODEL_BREAKER_COOLDOWN_S", "300"))


class _MemoryRateLimitCounter:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = {}
        self._cooldowns: dict[str, float] = {}
        self._lock = Lock()

    def record_ratelimit(self, model: str, now: float) -> None:
        with self._lock:
            dq = self._hits.setdefault(model, deque())
            dq.append(now)
            cutoff = now - MODEL_BREAKER_WINDOW_S
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= MODEL_BREAKER_THRESHOLD:
                self._cooldowns[model] = now + MODEL_BREAKER_COOLDOWN_S
                dq.clear()

    def is_cooling_down(self, model: str, now: float) -> bool:
        with self._lock:
            until = self._cooldowns.get(model, 0.0)
            if until and until > now:
                return True
            if until:
                self._cooldowns.pop(model, None)
            return False


_memory_rl = _MemoryRateLimitCounter()


class ModelBreaker:
    """Per-model rate-limit tripwire, Redis-shared across replicas.

    Contract:
      - record_ratelimit(model) after every 429/RateLimitError.
      - is_cooling_down(model) before each attempt in the pool — skip the
        model if True.
    """

    def _cooldown_key(self, model: str) -> str:
        return f"caia:ai-decision:model-cooldown:{model}"

    def _hits_key(self, model: str) -> str:
        return f"caia:ai-decision:model-ratelimit-hits:{model}"

    def record_ratelimit(self, model: str) -> None:
        now = time.time()
        if _redis_client is not None:
            try:
                hits_key = self._hits_key(model)
                cooldown_key = self._cooldown_key(model)
                member = f"{now}:{time.monotonic_ns()}"
                pipe = _redis_client.pipeline()
                pipe.zadd(hits_key, {member: now})
                pipe.zremrangebyscore(hits_key, 0, now - MODEL_BREAKER_WINDOW_S)
                pipe.expire(hits_key, MODEL_BREAKER_WINDOW_S * 2)
                pipe.zcard(hits_key)
                _, _, _, hits = pipe.execute()
                if hits >= MODEL_BREAKER_THRESHOLD:
                    _redis_client.setex(cooldown_key, MODEL_BREAKER_COOLDOWN_S, "1")
                    _redis_client.delete(hits_key)
                    logger.warning(
                        "caia_ai_decision: model %s tripped ModelBreaker "
                        "(%d rate-limit hits in %ds) — cooling down for %ds",
                        model, hits, MODEL_BREAKER_WINDOW_S, MODEL_BREAKER_COOLDOWN_S,
                    )
                return
            except Exception:  # noqa: BLE001
                logger.warning(
                    "caia_ai_decision: Redis write failed for ModelBreaker %s, "
                    "recording in-process this call", model,
                )
        _memory_rl.record_ratelimit(model, now)

    def is_cooling_down(self, model: str) -> bool:
        if _redis_client is not None:
            try:
                return _redis_client.exists(self._cooldown_key(model)) > 0
            except Exception:  # noqa: BLE001
                logger.warning(
                    "caia_ai_decision: Redis read failed for ModelBreaker %s, "
                    "using in-process cooldown table", model,
                )
        return _memory_rl.is_cooling_down(model, time.time())


model_breaker = ModelBreaker()
