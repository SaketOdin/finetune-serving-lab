"""Optional: generate *additional* synthetic tickets with Claude.

Use this to add phrasing diversity the templates lack. Output rows go through
the same cleaning pipeline as templated rows; the grounding check in
:func:`ftl.data.clean.ungrounded_fields` drops any row whose label values are
not verbatim spans of its text (a common LLM data-generation failure).

The committed dataset does **not** use this, so the repo needs no API key.
"""

from __future__ import annotations

import asyncio
from typing import Any

from ftl.claude import structured_call
from ftl.schema import CATEGORIES, json_schema
from ftl.settings import Settings

GEN_SYSTEM = (
    "You write realistic, varied customer-support tickets for a consumer electronics and "
    "subscriptions retailer, each paired with the exact structured fields a careful human "
    "annotator would extract. Use fictional people only, and only example.com / example.org "
    "email domains. Values for customer_name, order_id, product and contact_email must be "
    "copied character-for-character from the ticket text, or null if absent. Vary length, tone, "
    "formatting (emails, chat messages, terse notes), typos and which fields are present."
)


def batch_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "tickets": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}, "label": json_schema()},
                    "required": ["text", "label"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["tickets"],
        "additionalProperties": False,
    }


async def generate_with_claude(
    client: Any, settings: Settings, n_batches: int = 6, per_batch: int = 10
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(settings.claude_concurrency)

    async def one(i: int) -> list[dict[str, Any]]:
        category = CATEGORIES[i % len(CATEGORIES)]
        user = (
            f"Write {per_batch} distinct tickets whose issue_category is '{category}'. "
            "Mix priorities (including tickets with no urgency signal, which are 'medium') and "
            "include some tickets that mention refunds without requesting one."
        )
        async with sem:
            result = await structured_call(
                client, model=settings.claude_model, effort=settings.claude_effort,
                max_tokens=settings.claude_max_tokens, system=GEN_SYSTEM, user=user,
                schema=batch_schema(),
            )
        if result.data is None:
            return []
        return [
            {"template_id": f"claude-{category}", "source": f"claude:{result.model}", **t}
            for t in result.data.get("tickets", [])
            if isinstance(t, dict)
        ]

    batches = await asyncio.gather(*(one(i) for i in range(n_batches)))
    rows = [row for batch in batches for row in batch]
    for i, row in enumerate(rows):
        row["id"] = f"claude-{i:05d}"
    return rows
