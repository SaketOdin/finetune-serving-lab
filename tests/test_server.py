"""Serving layer with a stub engine: API contract, readiness, batching, backpressure, metrics."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from ftl.eval.predictors import OpenAICompatPredictor
from ftl.eval.run import evaluate
from ftl.inference import GenOutput
from ftl.prompts import render_prompt
from ftl.serve.app import _apply_stop, create_app
from ftl.serve.batcher import MicroBatcher, QueueFullError
from ftl.serve.engine import StubEngine
from ftl.serve.loadtest import run_load
from ftl.settings import Settings

TICKET = ("Hi, I was charged twice for my Orbit router this month. Order ORD-123456. "
          "Please refund me. Thanks, Ava Patel (ava.patel@example.com)")


def _settings(**kw: object) -> Settings:
    return Settings(engine="stub", **kw)  # type: ignore[arg-type]


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(_settings(), StubEngine())) as c:
        yield c


def test_health_ready_models(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    r = client.get("/readyz")
    assert r.status_code == 200 and r.json()["ready"] is True
    assert client.get("/v1/models").json()["data"][0]["id"] == "ticket-extractor"


def test_not_ready_before_startup() -> None:
    c = TestClient(create_app(_settings(), StubEngine()))  # no context manager -> lifespan not run
    assert c.get("/readyz").status_code == 503
    assert c.post("/v1/extract", json={"text": TICKET}).status_code == 503


def test_extract_returns_validated_fields(client: TestClient) -> None:
    r = client.post("/v1/extract", json={"text": TICKET})
    assert r.status_code == 200
    body = r.json()
    assert body["valid"] is True
    assert body["fields"]["order_id"] == "ORD-123456"
    assert body["fields"]["refund_requested"] is True
    assert body["fields"]["contact_email"] == "ava.patel@example.com"
    assert body["completion_tokens"] > 0


def test_extract_validates_input(client: TestClient) -> None:
    assert client.post("/v1/extract", json={"text": ""}).status_code == 422
    assert client.post("/v1/extract", json={}).status_code == 422


def test_openai_compatible_completions(client: TestClient) -> None:
    r = client.post("/v1/completions", json={"model": "x", "prompt": render_prompt(TICKET), "max_tokens": 50,
                                             "stop": ["ORD"]})
    body = r.json()
    assert r.status_code == 200 and body["object"] == "text_completion"
    choice = body["choices"][0]
    assert choice["finish_reason"] == "stop" and "ORD" not in choice["text"]
    usage = body["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_metrics_exposed(client: TestClient) -> None:
    client.post("/v1/extract", json={"text": TICKET})
    text = client.get("/metrics").text
    for name in ("ftl_requests_total", "ftl_batch_size", "ftl_request_seconds", "ftl_queue_depth",
                 "ftl_extract_json_valid_total"):
        assert name in text


def test_engine_failure_returns_500() -> None:
    with TestClient(create_app(_settings(), StubEngine(fail=True))) as c:
        assert c.post("/v1/extract", json={"text": TICKET}).status_code == 500


def test_apply_stop() -> None:
    assert _apply_stop("abc\ndef", ["\n"]) == ("abc", "stop")
    assert _apply_stop("abcdef", "cd") == ("ab", "stop")
    assert _apply_stop("abc", None) == ("abc", "length")


async def test_batcher_groups_concurrent_requests() -> None:
    engine = StubEngine(delay_s=0.05)
    b = MicroBatcher(engine, max_batch_size=4, max_wait_ms=50, max_queue=32)
    b.start()
    try:
        outs = await asyncio.gather(*(b.submit(render_prompt(TICKET), 20) for _ in range(8)))
    finally:
        await b.stop()
    assert len(outs) == 8 and all(isinstance(o, GenOutput) for o in outs)
    assert max(engine.batch_sizes) > 1  # requests were actually batched
    assert all(s <= 4 for s in engine.batch_sizes)
    assert sum(engine.batch_sizes) == 8


async def test_batcher_backpressure() -> None:
    b = MicroBatcher(StubEngine(), max_batch_size=1, max_wait_ms=0, max_queue=2)  # worker not started
    tasks = [asyncio.create_task(b.submit("p", 1)) for _ in range(2)]
    await asyncio.sleep(0)
    with pytest.raises(QueueFullError):
        await b.submit("p", 1)
    for t in tasks:
        t.cancel()


def test_queue_full_maps_to_429() -> None:
    settings = _settings(max_queue=1, max_batch_size=1, max_wait_ms=0)
    with TestClient(create_app(settings, StubEngine(delay_s=0.3))) as c:
        async def burst() -> list[int]:
            transport = httpx.ASGITransport(app=c.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as ac:
                rs = await asyncio.gather(*(ac.post("/v1/extract", json={"text": TICKET}) for _ in range(6)))
            return [r.status_code for r in rs]

        codes = c.portal.call(burst)  # type: ignore[union-attr]
    assert 429 in codes and 200 in codes


@pytest.fixture
async def asgi_client() -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(_settings(), StubEngine())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac


async def test_eval_and_loadtest_clients_against_server(asgi_client: httpx.AsyncClient) -> None:
    rows = [{"id": "1", "text": TICKET, "label": {
        "customer_name": "Ava Patel", "order_id": "ORD-123456", "product": "Orbit router",
        "issue_category": "billing", "priority": "medium", "refund_requested": True,
        "contact_email": "ava.patel@example.com"}}]
    pred = OpenAICompatPredictor("http://test", "ticket-extractor", client=asgi_client)
    result = await evaluate(pred, rows, name="server", where="test")
    assert result["metrics"]["exact_match_rate"] == 1.0

    load = await run_load("http://test", "m", [render_prompt(TICKET)], n_requests=20, concurrency=5,
                          max_tokens=20, client=asgi_client)
    assert load["ok"] == 20 and load["statuses"] == {"200": 20} and load["requests_per_s"] > 0
