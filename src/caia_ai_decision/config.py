"""Runtime configuration, all overridable via env vars.

Per all-credentials-in-vault: this module never hardcodes secrets. Any
credential value (e.g. CAIA_LITELLM_API_KEY) must be injected into the
process environment by the deployment layer (ESO for k8s, an entrypoint
script for compose) which itself reads from Vault. This module only reads
what's already in the environment.
"""
from __future__ import annotations

import os


class Settings:
    LITELLM_BASE_URL: str = os.getenv("CAIA_LITELLM_BASE_URL", "http://stolution-litellm:4000")
    LITELLM_API_KEY: str = os.getenv("CAIA_LITELLM_API_KEY", "")

    KAFKA_BOOTSTRAP_SERVERS: str = os.getenv("CAIA_KAFKA_BOOTSTRAP", "stolution-kafka:9092")
    KAFKA_AUDIT_TOPIC: str = os.getenv("CAIA_KAFKA_AUDIT_TOPIC", "caia.llm.decisions")

    REDIS_URL: str = os.getenv("CAIA_REDIS_URL", "redis://stolution-redis:6379/3")

    TOKEN_TRACKER_URL: str = os.getenv("CAIA_TOKEN_TRACKER_URL", "http://caia-token-tracker:8080")

    DEFAULT_TIMEOUT_S: float = float(os.getenv("CAIA_DECISION_TIMEOUT_S", "30"))
    MAX_RETRIES: int = int(os.getenv("CAIA_DECISION_MAX_RETRIES", "3"))

    CIRCUIT_BREAKER_WINDOW_S: int = int(os.getenv("CAIA_CB_WINDOW_S", "900"))
    CIRCUIT_BREAKER_THRESHOLD: float = float(os.getenv("CAIA_CB_THRESHOLD", "0.30"))
    CIRCUIT_BREAKER_MIN_CALLS: int = int(os.getenv("CAIA_CB_MIN_CALLS", "5"))

    COST_CAP_FAIL_OPEN: bool = os.getenv("CAIA_COST_CAP_FAIL_OPEN", "true").lower() == "true"


settings = Settings()
