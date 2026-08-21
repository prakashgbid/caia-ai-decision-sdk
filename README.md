# caia-ai-decision-sdk

> **Alpha — API stability not yet guaranteed.** External contributions welcome after v1.0.0. Until then this repo is developed in the open by the CAIA team only. See [CONTRIBUTING.md](CONTRIBUTING.md).

[![CI](https://github.com/prakashgbid/caia-ai-decision-sdk/actions/workflows/ci.yml/badge.svg)](https://github.com/prakashgbid/caia-ai-decision-sdk/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Install** (PyPI publish pending; install from tag):

```bash
pip install "caia-ai-decision-sdk @ git+https://github.com/prakashgbid/caia-ai-decision-sdk@v0.3.0"
```

Shared Python SDK used by CAIA code services to call LLMs as **function-style
intelligent-decision leaves**. Enforces `code-first-ai-only-for-decisions`:
code owns control flow, retries, fallbacks, budgets, and audit; the LLM is
called with a structured prompt + context and returns a validated,
schema-typed response — never a free-form answer that code has to interpret.

## Install

Workspace member of the `caia-platform` uv workspace
(`python/caia-ai-decision-sdk`, picked up automatically by the root
`[tool.uv.workspace] members = ["python/*"]`). From another package in the
monorepo:

```bash
uv add caia-ai-decision-sdk --editable ../caia-ai-decision-sdk
```

Or, for services outside the uv workspace (e.g. apps/ with a plain
`requirements.txt`, like caia-orchestrator):

```
caia-ai-decision-sdk @ git+file:///home/s903/caia-platform@main#subdirectory=python/caia-ai-decision-sdk
```

A prebuilt wheel is also available at
`python/caia-ai-decision-sdk/dist/*.whl` for `pip install <path>`.

## Usage

```python
from caia_ai_decision import decide
from caia_ai_decision.schemas import TicketClassification

result = decide(
    decision_type="classify_ticket",
    context={"ticket": {"key": "STOL-1234", "summary": "Login fails on SSO"}},
)
# result is always a validated TicketClassification instance —
# either the LLM's answer, or the registry's code-defined fallback.
print(result.sf_id, result.confidence, result.reasoning)
```

You can override the schema/fallback per call:

```python
from caia_ai_decision.schemas import RouteFailure

result = decide(
    decision_type="route_failure",
    context={"error": "connection timeout", "attempt": 2},
    fallback=RouteFailure(action="escalate", reason="LLM unavailable"),
)
```

## Registered decisions (starter set)

| decision_type       | schema               | model          |
|----------------------|-----------------------|----------------|
| `classify_ticket`    | `TicketClassification`| claude-sonnet  |
| `route_failure`      | `RouteFailure`         | claude-haiku   |
| `summarize_change`   | `SummarizeChange`      | claude-haiku   |
| `is_pr_mergeable`    | `PrMergeability`       | claude-opus    |
| `generate_test_case` | `GenerateTestCase`     | claude-sonnet  |

Model tiers follow `model-routing-by-complexity`: Haiku for mechanical
decisions, Sonnet for template/classification work, Opus for
judgment-heavy merge decisions. Add more decisions at runtime with
`register_decision(DecisionSpec(...))`, or extend `registry.py` /
`schemas.py` / `prompts/*.jinja` directly for anything meant to be shared
platform-wide.

## Reliability

- **Retry**: up to 3 attempts (configurable) with exponential backoff on any
  call/parse failure.
- **Fallback**: after retries are exhausted, returns a code-defined default
  (per-call override, else the registry default). `decide()` only raises
  `DecisionError` if no fallback is available at all — otherwise it always
  returns a validated schema instance.
- **Timeout**: 30s per LLM call by default (`timeout=` override, or
  `CAIA_DECISION_TIMEOUT_S`).
- **Cost cap**: checks `caia-token-tracker`'s `/budget/status` before every
  call; if the global $/hr cap is exceeded, skips the LLM call entirely and
  returns the fallback. Fails **open** (proceeds with the call) if the
  tracker is unreachable — set `CAIA_COST_CAP_FAIL_OPEN=false` to fail
  closed instead.
- **Circuit breaker**: sliding 15-minute failure-rate window per
  `decision_type`, shared across processes via Redis (`CAIA_REDIS_URL`);
  degrades to a per-process in-memory window if Redis is unreachable rather
  than failing closed. Opens (skips the LLM call) once failures exceed 30%
  of at least 5 calls in the window.
- **Audit log**: every call (success or fallback) publishes a record to
  Kafka topic `caia.llm.decisions` — `decision_type`, `model`, `tokens`,
  `cost_usd`, `response`, `wall_time_s`, `used_fallback`. Publishing runs on
  a background thread and never blocks or fails the calling decision.

## Delivery

All calls go through the LiteLLM proxy at `http://stolution-litellm:4000`
(k8s service `litellm.stolution-ai.svc.cluster.local:4000`) — this SDK never
calls Anthropic or OpenRouter directly. Model names (`claude-sonnet`,
`claude-haiku`, `claude-opus`) must be registered as LiteLLM proxy aliases;
LiteLLM routes each to the right backend (Anthropic direct vs OpenRouter
free-tier) per `e1-hybrid-stack`.

## Configuration (env vars)

| Var | Default | Purpose |
|---|---|---|
| `CAIA_LITELLM_BASE_URL` | `http://stolution-litellm:4000` | LiteLLM proxy |
| `CAIA_LITELLM_API_KEY` | *(empty)* | Bearer token — inject via ESO/Vault, never hardcode |
| `CAIA_KAFKA_BOOTSTRAP` | `stolution-kafka:9092` | Audit log |
| `CAIA_KAFKA_AUDIT_TOPIC` | `caia.llm.decisions` | Audit topic |
| `CAIA_REDIS_URL` | `redis://stolution-redis:6379/3` | Circuit breaker state |
| `CAIA_TOKEN_TRACKER_URL` | `http://caia-token-tracker:8080` | Cost cap |
| `CAIA_DECISION_TIMEOUT_S` | `30` | Per-call timeout |
| `CAIA_DECISION_MAX_RETRIES` | `3` | Retry attempts |
| `CAIA_CB_WINDOW_S` | `900` | Circuit breaker window |
| `CAIA_CB_THRESHOLD` | `0.30` | Circuit breaker failure-rate trigger |
| `CAIA_CB_MIN_CALLS` | `5` | Min calls before breaker can open |
| `CAIA_COST_CAP_FAIL_OPEN` | `true` | Behavior when token-tracker is unreachable |

## Tests

```bash
cd python/caia-ai-decision-sdk
pip install -e ".[dev]"
pytest -v
```

12 cases: one happy path per registered decision (5), retry-then-success,
fallback with explicit override, fallback via registry default,
`DecisionError` when no fallback exists, circuit-breaker short-circuit,
cost-cap short-circuit, and unknown-decision-type error.
