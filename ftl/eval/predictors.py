"""Predictors: anything that turns ticket texts into raw model output.

* :class:`HFPredictor` - local transformers model, optionally with a LoRA adapter
  (base model vs fine-tuned model).
* :class:`OpenAICompatPredictor` - any server speaking ``/v1/completions``: vLLM
  on a GPU or this repo's FastAPI server. Sends the exact training prompt.
* :class:`ClaudePredictor` - frontier API baseline with JSON-schema output.
* :class:`RulesPredictor` - regex/keyword floor baseline, no model.
* :class:`EchoGoldPredictor` - test double returning gold labels (sanity checks).
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from ftl.claude import structured_call
from ftl.prompts import CLAUDE_SYSTEM_PROMPT, render_prompt
from ftl.schema import json_schema
from ftl.settings import Effort


@dataclass
class Prediction:
    text: str
    latency_s: float
    input_tokens: int
    output_tokens: int
    error: str | None = None


class Predictor(Protocol):
    name: str
    model: str

    async def predict(self, texts: list[str]) -> list[Prediction]: ...


class HFPredictor:
    def __init__(self, model_id: str, adapter_path: str | None = None, batch_size: int = 8,
                 max_new_tokens: int = 160, device: str = "auto") -> None:
        from ftl.inference import HFGenerator

        self._gen = HFGenerator(model_id, adapter_path, device=device)
        self.name = "hf-finetuned" if adapter_path else "hf-base"
        self.model = model_id + (f" + {adapter_path}" if adapter_path else "")
        self.device = self._gen.device
        self._batch_size = batch_size
        self._max_new_tokens = max_new_tokens

    async def predict(self, texts: list[str]) -> list[Prediction]:
        out: list[Prediction] = []
        for i in range(0, len(texts), self._batch_size):
            prompts = [render_prompt(t) for t in texts[i:i + self._batch_size]]
            start = time.perf_counter()
            gens = await asyncio.to_thread(self._gen.generate, prompts, self._max_new_tokens)
            elapsed = time.perf_counter() - start
            # Batch latency is attributed to every item in the batch (what a caller would wait).
            out.extend(Prediction(g.text, elapsed, g.prompt_tokens, g.completion_tokens) for g in gens)
        return out


class OpenAICompatPredictor:
    def __init__(self, base_url: str, model: str, max_tokens: int = 160, concurrency: int = 8,
                 timeout_s: float = 120.0, client: httpx.AsyncClient | None = None) -> None:
        self.name = "openai-compatible"
        self.model = model
        self._url = base_url.rstrip("/") + "/v1/completions"
        self._max_tokens = max_tokens
        self._sem = asyncio.Semaphore(concurrency)
        self._client = client or httpx.AsyncClient(timeout=timeout_s)

    async def _one(self, text: str) -> Prediction:
        body = {
            "model": self.model,
            "prompt": render_prompt(text),
            "max_tokens": self._max_tokens,
            "temperature": 0,
            "stop": ["\n"],  # the target JSON is a single line
        }
        async with self._sem:
            start = time.perf_counter()
            try:
                resp = await self._client.post(self._url, json=body)
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                return Prediction("", time.perf_counter() - start, 0, 0, error=repr(exc))
            elapsed = time.perf_counter() - start
        data = resp.json()
        usage = data.get("usage", {})
        return Prediction(
            text=data["choices"][0]["text"],
            latency_s=elapsed,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
        )

    async def predict(self, texts: list[str]) -> list[Prediction]:
        return list(await asyncio.gather(*(self._one(t) for t in texts)))


class ClaudePredictor:
    def __init__(self, client: Any, model: str, effort: Effort, max_tokens: int = 4096,
                 concurrency: int = 4) -> None:
        self.name = "claude"
        self.model = model
        self._client = client
        self._effort = effort
        self._max_tokens = max_tokens
        self._sem = asyncio.Semaphore(concurrency)

    async def _one(self, text: str) -> Prediction:
        async with self._sem:
            start = time.perf_counter()
            try:
                r = await structured_call(
                    self._client, model=self.model, effort=self._effort, max_tokens=self._max_tokens,
                    system=CLAUDE_SYSTEM_PROMPT, user=f"<ticket>\n{text}\n</ticket>", schema=json_schema(),
                )
            except Exception as exc:  # network / API errors are recorded, not fatal to the run
                return Prediction("", time.perf_counter() - start, 0, 0, error=repr(exc))
        out_text = json.dumps(r.data) if r.data is not None else r.raw_text
        err = f"stop_reason={r.stop_reason}" if r.data is None else None
        return Prediction(out_text, r.latency_s, r.input_tokens, r.output_tokens, error=err)

    async def predict(self, texts: list[str]) -> list[Prediction]:
        return list(await asyncio.gather(*(self._one(t) for t in texts)))


class RulesPredictor:
    """Regex/keyword floor baseline (see :mod:`ftl.baseline`)."""

    def __init__(self) -> None:
        from ftl.baseline import rule_based_extract

        self._extract = rule_based_extract
        self.name = "rules"
        self.model = "regex+keywords"

    async def predict(self, texts: list[str]) -> list[Prediction]:
        out = []
        for t in texts:
            start = time.perf_counter()
            text = json.dumps(self._extract(t))
            out.append(Prediction(text, time.perf_counter() - start, 0, 0))
        return out


class EchoGoldPredictor:
    """Returns a fixed mapping text -> output; used in tests and as a metric sanity check."""

    def __init__(self, outputs: dict[str, str]) -> None:
        self.name = "echo"
        self.model = "echo"
        self._outputs = outputs

    async def predict(self, texts: list[str]) -> list[Prediction]:
        return [Prediction(self._outputs.get(t, ""), 0.0, len(t.split()), 10) for t in texts]

