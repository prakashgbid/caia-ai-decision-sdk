"""Renders the static (cacheable) system prompt from a Jinja template and
builds the two-message payload sent to LiteLLM: a static system turn
(marked cache_control=ephemeral) plus a dynamic user turn carrying the
per-call context as JSON. Splitting it this way is what makes prompt
caching effective — the system turn is byte-identical across calls to the
same decision_type, only the user turn changes.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

_PROMPTS_DIR = Path(__file__).parent / "prompts"

_env = Environment(
    loader=FileSystemLoader(str(_PROMPTS_DIR)),
    autoescape=select_autoescape(disabled_extensions=("jinja",)),
    trim_blocks=True,
    lstrip_blocks=True,
)


def render_system_prompt(template_name: str, **template_vars: Any) -> str:
    template = _env.get_template(template_name)
    return template.render(**template_vars)


def build_messages(template_name: str, context: dict[str, Any]) -> list[dict[str, Any]]:
    system_text = render_system_prompt(template_name)
    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": system_text,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        {
            "role": "user",
            "content": (
                "Context (JSON):\n"
                f"{json.dumps(context, default=str, indent=2)}\n\n"
                "Respond with ONLY a single JSON object matching the required "
                "schema. No markdown fences, no prose outside the JSON object."
            ),
        },
    ]
