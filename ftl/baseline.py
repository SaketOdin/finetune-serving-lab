"""Rule-based extractor: regexes + keyword lists + a product-catalog lookup.

Two jobs:
1. A *floor* baseline in the eval - if a fine-tuned LLM can't beat this, the
   fine-tune isn't earning its GPU bill.
2. The deterministic "model" behind the server's stub engine, so the API,
   batching and metrics can be exercised and load-tested without torch.

It knows the product catalog (as a real support system would) but nothing
else about the generator.
"""

from __future__ import annotations

import re
from typing import Any

from ftl.data.templated import PRODUCTS

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_ORDER = re.compile(r"\bORD-\d{6}\b")
_NAME_PATTERNS = [
    re.compile(r"(?:Thanks|Regards|Best),?\s*\n?\s*([A-Z][a-z]+ [A-Z][a-z]+)"),
    re.compile(r"^([A-Z][a-z]+ [A-Z][a-z]+) here\b", re.M),
    re.compile(r"(?:^|\s)(?:-|--)\s*([A-Z][a-z]+ [A-Z][a-z]+)\b"),
    re.compile(r"^([A-Z][a-z]+ [A-Z][a-z]+)\s*(?:$|[,/(])", re.M),
]
_CATEGORY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("returns", ("return", "exchange", "sent back", "wrong item", "received something else")),
    ("account", ("log in", "login", "account", "password", "two-factor")),
    ("billing", ("charged", "invoice", "billed", "promo code", "pricing", "billing")),
    ("shipping", ("arrived", "tracking", "delivery", "delivered", "address", "courier", "ships")),
    ("technical", ("crash", "pair", "error", "firmware", "sync", "battery", "bluetooth")),
]


def extract_ticket_text(prompt: str) -> str:
    """Pull the ticket body back out of a rendered prompt (stub engine input)."""
    m = re.search(r"### Ticket:\n(.*?)\n\n### JSON:", prompt, re.S)
    return m.group(1) if m else prompt


def rule_based_extract(text: str) -> dict[str, Any]:
    low = text.lower()
    email = _EMAIL.search(text)
    order = _ORDER.search(text)
    product = next((p for p in PRODUCTS if p in text), None)
    name = None
    for pat in _NAME_PATTERNS:
        m = pat.search(text)
        if m and m.group(1) not in (product or ""):
            name = m.group(1)
            break
    category = next((c for c, kws in _CATEGORY_KEYWORDS if any(k in low for k in kws)), "other")
    if any(k in low for k in ("no rush", "not urgent")):
        priority = "low"
    elif any(k in low for k in ("urgent", "asap", "critical", "today")):
        priority = "urgent"
    elif any(k in low for k in ("soon", "important")):
        priority = "high"
    else:
        priority = "medium"
    refund = ("refund" in low or "money back" in low) and "don't want a refund" not in low
    return {
        "customer_name": name,
        "order_id": order.group(0) if order else None,
        "product": product,
        "issue_category": category,
        "priority": priority,
        "refund_requested": refund,
        "contact_email": email.group(0) if email else None,
    }
