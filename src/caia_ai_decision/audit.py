"""Publishes every decide() outcome to Kafka topic caia.llm.decisions.

Runs on a single dedicated background thread with its own asyncio loop so
decide() itself stays fully synchronous, and a Kafka outage never blocks or
fails a decision — it only means that call's audit record gets dropped
(logged locally instead).
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from typing import Any

from .config import settings

logger = logging.getLogger("caia_ai_decision.audit")

try:
    from aiokafka import AIOKafkaProducer
except ImportError:  # pragma: no cover - aiokafka is a declared dependency
    AIOKafkaProducer = None  # type: ignore[assignment,misc]


class _AuditPublisher:
    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._producer: Any = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._lock = threading.Lock()

    def _start(self) -> None:
        with self._lock:
            if self._thread is not None:
                return
            self._thread = threading.Thread(
                target=self._run, name="caia-ai-decision-audit", daemon=True
            )
            self._thread.start()
            self._ready.wait(timeout=5)

    def _run(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._init_producer())
        self._ready.set()
        self._loop.run_forever()

    async def _init_producer(self) -> None:
        if AIOKafkaProducer is None:
            self._producer = None
            return
        try:
            self._producer = AIOKafkaProducer(
                bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS,
                value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
            )
            await self._producer.start()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "caia_ai_decision: audit Kafka producer unavailable (%s); "
                "audit events will be logged locally instead, not blocking decisions.",
                exc,
            )
            self._producer = None

    async def _send(self, record: dict[str, Any]) -> None:
        if self._producer is None:
            logger.info("caia_ai_decision.audit (no-kafka): %s", record)
            return
        try:
            await self._producer.send_and_wait(settings.KAFKA_AUDIT_TOPIC, record)
        except Exception as exc:  # noqa: BLE001
            logger.warning("caia_ai_decision: failed to publish audit record (%s)", exc)

    def publish(self, record: dict[str, Any]) -> None:
        self._start()
        if self._loop is None:
            return
        try:
            asyncio.run_coroutine_threadsafe(self._send(record), self._loop)
        except Exception as exc:  # noqa: BLE001
            logger.warning("caia_ai_decision: could not schedule audit publish (%s)", exc)


_publisher = _AuditPublisher()


def publish_decision_audit(
    *,
    decision_type: str,
    model: str,
    tokens: dict[str, Any],
    cost_usd: float,
    response: Any,
    wall_time_s: float,
    used_fallback: bool,
) -> None:
    record = {
        "decision_type": decision_type,
        "model": model,
        "tokens": tokens,
        "cost_usd": cost_usd,
        "response": response,
        "wall_time_s": wall_time_s,
        "used_fallback": used_fallback,
        "ts": time.time(),
    }
    _publisher.publish(record)
