"""FastAPI inference server (CPU fallback for vLLM).

Endpoints
* ``POST /v1/extract``      ticket text -> validated JSON fields (the product API)
* ``POST /v1/completions``  minimal OpenAI-compatible subset, so the same eval
                            and load-test clients work against vLLM and this server
* ``GET  /v1/models``       OpenAI-style model list
* ``GET  /healthz``         liveness (process is up)
* ``GET  /readyz``          readiness (model loaded) - gate traffic on this
* ``GET  /metrics``         Prometheus

Run: ``FTL_ENGINE=hf FTL_ADAPTER_PATH=outputs/.../adapter uvicorn --factory ftl.serve.app:create_app``
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, ValidationError

from ftl.eval.metrics import extract_json_object
from ftl.log import configure_logging, get_logger
from ftl.prompts import render_prompt
from ftl.schema import TicketFields
from ftl.serve.batcher import MicroBatcher, QueueFullError
from ftl.serve.engine import Engine, HFEngine, StubEngine
from ftl.serve.metrics import JSON_VALID, REJECTED, REQUEST_SECONDS, REQUESTS, TOKENS
from ftl.settings import Settings, get_settings

log = get_logger(__name__)


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8000)


class ExtractResponse(BaseModel):
    fields: dict[str, Any] | None
    valid: bool
    raw: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str = Field(min_length=1, max_length=32000)
    max_tokens: int = Field(default=160, ge=1, le=2048)
    temperature: float = 0.0  # accepted for compatibility; generation is greedy
    stop: list[str] | str | None = None


def _apply_stop(text: str, stop: list[str] | str | None) -> tuple[str, str]:
    stops = [stop] if isinstance(stop, str) else (stop or [])
    cut = min((i for s in stops if s and (i := text.find(s)) != -1), default=-1)
    return (text[:cut], "stop") if cut != -1 else (text, "length")


def build_engine(settings: Settings) -> Engine:
    if settings.engine == "hf":
        return HFEngine(settings.model_id, settings.adapter_path)
    return StubEngine()


def create_app(settings: Settings | None = None, engine: Engine | None = None) -> FastAPI:
    settings = settings or get_settings()
    engine = engine or build_engine(settings)
    state: dict[str, Any] = {"ready": False}
    batcher = MicroBatcher(engine, settings.max_batch_size, settings.max_wait_ms, settings.max_queue)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.env)
        t0 = time.perf_counter()
        await asyncio.to_thread(engine.load)  # don't block the event loop while weights load
        batcher.start()
        state["ready"] = True
        log.info("engine_ready", engine=engine.name, load_s=round(time.perf_counter() - t0, 2))
        yield
        state["ready"] = False
        await batcher.stop()

    app = FastAPI(title="finetune-serving-lab", version="0.1.0", lifespan=lifespan)

    async def _generate(route: str, prompt: str, max_tokens: int) -> Any:
        if not state["ready"]:
            REQUESTS.labels(route, "503").inc()
            raise HTTPException(503, "model not ready")
        start = time.perf_counter()
        try:
            out = await asyncio.wait_for(batcher.submit(prompt, max_tokens), settings.request_timeout_s)
        except QueueFullError:
            REJECTED.labels("queue_full").inc()
            REQUESTS.labels(route, "429").inc()
            raise HTTPException(429, "server busy, retry later", headers={"Retry-After": "1"}) from None
        except TimeoutError:
            REQUESTS.labels(route, "504").inc()
            raise HTTPException(504, "inference timed out") from None
        except Exception as exc:
            log.exception("inference_failed")
            REQUESTS.labels(route, "500").inc()
            raise HTTPException(500, "inference failed") from exc
        elapsed = time.perf_counter() - start
        REQUEST_SECONDS.labels(route).observe(elapsed)
        REQUESTS.labels(route, "200").inc()
        TOKENS.labels("prompt").inc(out.prompt_tokens)
        TOKENS.labels("completion").inc(out.completion_tokens)
        return out, elapsed

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(response: Response) -> dict[str, Any]:
        if not state["ready"]:
            response.status_code = 503
        return {"ready": state["ready"], "engine": engine.name, "queue_depth": batcher.depth}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": settings.served_model_name, "object": "model",
                                            "owned_by": "finetune-serving-lab", "root": engine.name}]}

    @app.post("/v1/extract", response_model=ExtractResponse)
    async def extract(req: ExtractRequest) -> ExtractResponse:
        out, elapsed = await _generate("extract", render_prompt(req.text), settings.max_new_tokens)
        parsed = extract_json_object(out.text)
        valid = False
        if parsed is not None:
            try:
                TicketFields.model_validate(parsed)
                valid = True
            except ValidationError:
                pass
        JSON_VALID.labels(str(valid).lower()).inc()
        return ExtractResponse(fields=parsed, valid=valid, raw=out.text, prompt_tokens=out.prompt_tokens,
                               completion_tokens=out.completion_tokens, latency_ms=round(elapsed * 1000, 2))

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest) -> dict[str, Any]:
        out, _ = await _generate("completions", req.prompt, req.max_tokens)
        text, finish = _apply_stop(out.text, req.stop)
        return {
            "id": f"cmpl-{uuid.uuid4().hex[:24]}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": req.model or settings.served_model_name,
            "choices": [{"index": 0, "text": text, "finish_reason": finish, "logprobs": None}],
            "usage": {"prompt_tokens": out.prompt_tokens, "completion_tokens": out.completion_tokens,
                      "total_tokens": out.prompt_tokens + out.completion_tokens},
        }

    return app

