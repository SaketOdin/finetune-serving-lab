"""The extraction task: support ticket text -> a fixed JSON object.

This module is the single source of truth for the target schema. The data
generator, training prompts, metrics, the Claude baseline (JSON-schema
structured output) and the server all import from here, so the task definition
cannot drift between training and evaluation.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

IssueCategory = Literal["billing", "shipping", "technical", "account", "returns", "other"]
Priority = Literal["low", "medium", "high", "urgent"]

CATEGORIES: tuple[str, ...] = ("billing", "shipping", "technical", "account", "returns", "other")
PRIORITIES: tuple[str, ...] = ("low", "medium", "high", "urgent")


class TicketFields(BaseModel):
    """Fields extracted from one support ticket. ``None`` means "not mentioned"."""

    model_config = ConfigDict(extra="forbid")

    customer_name: str | None = Field(description="Full name of the customer, if given")
    order_id: str | None = Field(description="Order identifier such as ORD-123456, if given")
    product: str | None = Field(description="Product or plan the ticket is about, if given")
    issue_category: IssueCategory
    priority: Priority = Field(description="urgent/high/low only if the customer signals it; else medium")
    refund_requested: bool = Field(description="True only if the customer explicitly asks for a refund")
    contact_email: str | None = Field(description="Customer email address, if given")


FIELD_NAMES: tuple[str, ...] = tuple(TicketFields.model_fields)


def json_schema() -> dict[str, Any]:
    """JSON schema for structured outputs: every key required, nullable where optional,
    no additional properties (what strict structured-output modes expect)."""
    return {
        "type": "object",
        "properties": {
            "customer_name": {"type": ["string", "null"]},
            "order_id": {"type": ["string", "null"]},
            "product": {"type": ["string", "null"]},
            "issue_category": {"type": "string", "enum": list(CATEGORIES)},
            "priority": {"type": "string", "enum": list(PRIORITIES)},
            "refund_requested": {"type": "boolean"},
            "contact_email": {"type": ["string", "null"]},
        },
        "required": list(FIELD_NAMES),
        "additionalProperties": False,
    }


def to_json_dict(fields: TicketFields) -> dict[str, Any]:
    """Canonical dict form (fixed key order) used as the training target."""
    return {name: getattr(fields, name) for name in FIELD_NAMES}
