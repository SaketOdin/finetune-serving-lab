"""Prompt format shared by training, evaluation and serving.

Train/serve skew in the prompt is one of the most common silent failures with
fine-tuned models, so there is exactly one function that renders a prompt and
everything (trainer, HF predictor, FastAPI server, vLLM client) calls it.

We use a plain instruction format rather than a model-specific chat template so
the same adapter-less prompt works with any base model and the vLLM
``/v1/completions`` endpoint receives byte-identical input to training.
"""

from __future__ import annotations

import json
from typing import Any

from ftl.schema import CATEGORIES, FIELD_NAMES, PRIORITIES

INSTRUCTION = (
    "Extract the support ticket fields as a single JSON object with keys "
    f"{', '.join(FIELD_NAMES)}. "
    f"issue_category is one of {'/'.join(CATEGORIES)}; priority is one of {'/'.join(PRIORITIES)} "
    "(medium unless the customer signals otherwise); refund_requested is true only if the "
    "customer explicitly asks for a refund; use null for anything not mentioned."
)

RESPONSE_MARKER = "### JSON:\n"


def render_prompt(ticket_text: str) -> str:
    return f"### Instruction:\n{INSTRUCTION}\n\n### Ticket:\n{ticket_text.strip()}\n\n{RESPONSE_MARKER}"


def render_target(label: dict[str, Any]) -> str:
    """Compact, key-ordered JSON: short targets = fewer tokens to learn and to generate."""
    return json.dumps({k: label[k] for k in FIELD_NAMES}, ensure_ascii=False, separators=(", ", ": "))


# System prompt for the Claude baseline: same task statement as the fine-tuned model sees.
CLAUDE_SYSTEM_PROMPT = (
    "You are an information-extraction component in a customer-support pipeline. "
    + INSTRUCTION
    + " Copy names, order IDs, product names and emails exactly as written in the ticket."
)
