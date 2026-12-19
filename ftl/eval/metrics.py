"""Task metrics for structured extraction.

* ``json_valid_rate`` - output contains a parseable JSON object.
* ``schema_valid_rate`` - that object validates against :class:`TicketFields`.
* ``exact_match_rate`` - every field correct (the number a downstream
  automation actually cares about).
* ``per_field_accuracy`` - per-field exact match (invalid JSON counts as wrong).
* micro precision / recall / F1 over non-null (field, value) slots - rewards
  partially-correct outputs and penalises hallucinated values for fields that
  should be null.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from ftl.schema import FIELD_NAMES, TicketFields


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Return the first balanced top-level ``{...}`` in ``text`` parsed as JSON, else None.

    Fine-tuned models sometimes keep generating after the object; we score the
    first object only, which is also what the server returns.
    """
    start = text.find("{")
    while start != -1:
        depth, in_str, escape = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
                    return obj if isinstance(obj, dict) else None
        start = text.find("{", start + 1)
    return None


def _norm(value: Any) -> Any:
    return value.strip() if isinstance(value, str) else value


def slots(obj: dict[str, Any] | None) -> set[tuple[str, Any]]:
    if not obj:
        return set()
    return {(k, _norm(obj[k])) for k in FIELD_NAMES if k in obj and obj[k] is not None
            and isinstance(obj[k], str | bool | int | float)}


@dataclass
class ExampleScore:
    json_valid: bool
    schema_valid: bool
    field_correct: dict[str, bool]
    tp: int
    fp: int
    fn: int

    @property
    def exact_match(self) -> bool:
        return all(self.field_correct.values())


def score_example(gold: dict[str, Any], prediction_text: str) -> ExampleScore:
    pred = extract_json_object(prediction_text)
    schema_valid = False
    if pred is not None:
        try:
            TicketFields.model_validate(pred)
            schema_valid = True
        except ValidationError:
            pass
    field_correct = {
        k: pred is not None and k in pred and _norm(pred[k]) == _norm(gold[k]) for k in FIELD_NAMES
    }
    g, p = slots(gold), slots(pred)
    return ExampleScore(
        json_valid=pred is not None,
        schema_valid=schema_valid,
        field_correct=field_correct,
        tp=len(g & p),
        fp=len(p - g),
        fn=len(g - p),
    )


def aggregate(scores: Iterable[ExampleScore]) -> dict[str, Any]:
    scores = list(scores)
    n = len(scores)
    if n == 0:
        return {"n": 0}
    tp, fp, fn = (sum(getattr(s, a) for s in scores) for a in ("tp", "fp", "fn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": n,
        "json_valid_rate": sum(s.json_valid for s in scores) / n,
        "schema_valid_rate": sum(s.schema_valid for s in scores) / n,
        "exact_match_rate": sum(s.exact_match for s in scores) / n,
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
        "per_field_accuracy": {k: sum(s.field_correct[k] for s in scores) / n for k in FIELD_NAMES},
    }


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in [0, 100]); 0.0 for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(q / 100 * len(ordered)) - 1))
    return ordered[idx]
