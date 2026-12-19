from __future__ import annotations

import json

import pytest

from ftl.eval.metrics import aggregate, extract_json_object, percentile, score_example

GOLD = {
    "customer_name": "Ava Patel", "order_id": "ORD-123456", "product": None,
    "issue_category": "billing", "priority": "high", "refund_requested": True, "contact_email": None,
}


def test_extract_json_object_variants() -> None:
    assert extract_json_object('{"a": 1}') == {"a": 1}
    assert extract_json_object('Sure! {"a": {"b": "x}"}} trailing {"c": 2}') == {"a": {"b": "x}"}}
    assert extract_json_object('{"a": 1, "b": ') is None
    assert extract_json_object("no json here") is None
    assert extract_json_object("[1, 2]") is None
    assert extract_json_object('{bad} {"ok": true}') == {"ok": True}
    assert extract_json_object(r'{"q": "say \"hi\" {"}') == {"q": 'say "hi" {'}


def test_perfect_prediction() -> None:
    s = score_example(GOLD, json.dumps(GOLD))
    assert s.json_valid and s.schema_valid and s.exact_match
    assert (s.tp, s.fp, s.fn) == (5, 0, 0)  # 5 non-null slots (False counts as a value)


def test_invalid_json_scores_zero() -> None:
    s = score_example(GOLD, "I think the customer is Ava")
    assert not s.json_valid and not s.schema_valid and not s.exact_match
    assert (s.tp, s.fp, s.fn) == (0, 0, 5)


def test_partial_and_hallucinated_fields() -> None:
    pred = {**GOLD, "priority": "low", "product": "Orbit router"}  # one wrong, one hallucinated
    s = score_example(GOLD, json.dumps(pred))
    assert s.schema_valid and not s.exact_match
    assert s.field_correct["priority"] is False and s.field_correct["product"] is False
    assert s.field_correct["customer_name"] is True
    assert (s.tp, s.fp, s.fn) == (4, 2, 1)


def test_schema_invalid_but_json_valid() -> None:
    s = score_example(GOLD, json.dumps({**GOLD, "priority": "P1"}))
    assert s.json_valid and not s.schema_valid


def test_whitespace_in_strings_is_normalized() -> None:
    s = score_example(GOLD, json.dumps({**GOLD, "customer_name": " Ava Patel "}))
    assert s.field_correct["customer_name"]


def test_aggregate() -> None:
    scores = [score_example(GOLD, json.dumps(GOLD)), score_example(GOLD, "garbage")]
    m = aggregate(scores)
    assert m["n"] == 2
    assert m["json_valid_rate"] == 0.5
    assert m["exact_match_rate"] == 0.5
    assert m["micro_precision"] == 1.0
    assert m["micro_recall"] == 0.5
    assert m["micro_f1"] == pytest.approx(2 / 3)
    assert m["per_field_accuracy"]["issue_category"] == 0.5
    assert aggregate([]) == {"n": 0}


def test_percentile() -> None:
    assert percentile([], 50) == 0.0
    assert percentile([3.0, 1.0, 2.0], 50) == 2.0
    assert percentile(list(map(float, range(1, 101))), 95) == 95.0
    assert percentile([5.0], 99) == 5.0
