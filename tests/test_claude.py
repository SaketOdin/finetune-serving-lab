"""Claude baseline + data generator against a fake client (no API key needed)."""

from __future__ import annotations

import json

from ftl.claude import FALLBACK_BETA, FakeAnthropic, structured_call
from ftl.data.claude_gen import generate_with_claude
from ftl.data.clean import clean_rows
from ftl.eval.predictors import ClaudePredictor
from ftl.eval.run import evaluate
from ftl.schema import json_schema
from ftl.settings import Settings

LABEL = {
    "customer_name": "Ava Patel", "order_id": None, "product": None, "issue_category": "account",
    "priority": "medium", "refund_requested": False, "contact_email": None,
}
FORBIDDEN = {"temperature", "top_p", "top_k", "budget_tokens", "tool_choice"}


def _assert_request_shape(call: dict[str, object]) -> None:
    assert FORBIDDEN.isdisjoint(call)
    assert call["thinking"] == {"type": "adaptive"}
    assert call["betas"] == [FALLBACK_BETA] and call["fallbacks"] == "default"
    oc = call["output_config"]
    assert isinstance(oc, dict) and oc["format"]["type"] == "json_schema"
    msgs = call["messages"]
    assert isinstance(msgs, list) and msgs[-1]["role"] == "user"  # no assistant prefill


async def test_structured_call_parses_json_and_sends_valid_request() -> None:
    fake = FakeAnthropic(lambda s, u: (json.dumps(LABEL), "end_turn"))
    r = await structured_call(fake, model="claude-opus-5-5", effort="low", max_tokens=1000,
                              system="sys", user="ticket", schema=json_schema())
    assert r.data == LABEL and r.stop_reason == "end_turn" and r.input_tokens > 0
    _assert_request_shape(fake.calls[0])
    assert fake.calls[0]["output_config"]["effort"] == "low"


async def test_refusal_and_truncation_yield_no_data() -> None:
    for stop in ("refusal", "max_tokens"):
        def reply(s: str, u: str, stop: str = stop) -> tuple[str, str]:
            return '{"partial": ', stop

        fake = FakeAnthropic(reply)
        r = await structured_call(fake, model="m", effort="low", max_tokens=10, system="", user="x",
                                  schema={})
        assert r.data is None and r.stop_reason == stop


async def test_claude_predictor_end_to_end_eval() -> None:
    rows = [{"id": "a", "text": "Ava Patel here, can't log in.", "label": LABEL},
            {"id": "b", "text": "refuse me", "label": LABEL}]
    fake = FakeAnthropic(lambda s, u: ("", "refusal") if "refuse" in u else (json.dumps(LABEL), "end_turn"))
    result = await evaluate(ClaudePredictor(fake, "claude-opus-5-5", "low"), rows, name="claude", where="t")
    assert result["metrics"]["exact_match_rate"] == 0.5
    assert result["errors"] == 1
    assert result["examples"][1]["error"] == "stop_reason=refusal"
    assert "<ticket>" in fake.calls[0]["messages"][0]["content"]


async def test_claude_data_generator_output_is_cleaned() -> None:
    good = {"text": "Ava Patel here, I can't log in to my account at all.", "label": LABEL}
    hallucinated = {"text": "Someone can't log in to the account.", "label": LABEL}  # name not in text
    fake = FakeAnthropic(lambda s, u: (json.dumps({"tickets": [good, hallucinated]}), "end_turn"))
    rows = await generate_with_claude(fake, Settings(claude_concurrency=2), n_batches=2, per_batch=2)
    assert len(rows) == 4 and rows[0]["source"].startswith("claude:")
    kept, report = clean_rows(rows)
    assert len(kept) == 1  # one survivor: duplicate + 2 ungrounded removed
    assert report.dropped == {"ungrounded_label": 2, "duplicate": 1}
    _assert_request_shape(fake.calls[0])
