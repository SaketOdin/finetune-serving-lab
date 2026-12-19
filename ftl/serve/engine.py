"""Inference engines behind the FastAPI server.

``HFEngine`` runs a transformers model (+ merged LoRA adapter) on CPU or GPU.
``StubEngine`` is a deterministic, dependency-free engine (rule-based
extraction) for tests, demos and load-testing the serving layer itself.
"""

from __future__ import annotations

import json
import time
from typing import Protocol

from ftl.baseline import extract_ticket_text, rule_based_extract
from ftl.inference import GenOutput


class Engine(Protocol):
    name: str

    def load(self) -> None: ...
    def generate(self, prompts: list[str], max_new_tokens: int) -> list[GenOutput]: ...


class StubEngine:
    name = "stub-rules"

    def __init__(self, delay_s: float = 0.0, fail: bool = False) -> None:
        self.delay_s = delay_s
        self.fail = fail
        self.batch_sizes: list[int] = []

    def load(self) -> None:
        return None

    def generate(self, prompts: list[str], max_new_tokens: int) -> list[GenOutput]:
        if self.fail:
            raise RuntimeError("stub engine failure")
        self.batch_sizes.append(len(prompts))
        if self.delay_s:
            time.sleep(self.delay_s)
        outs = []
        for p in prompts:
            text = json.dumps(rule_based_extract(extract_ticket_text(p)))
            outs.append(GenOutput(text, prompt_tokens=len(p.split()), completion_tokens=len(text.split())))
        return outs


class HFEngine:
    def __init__(self, model_id: str, adapter_path: str | None = None) -> None:
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.name = model_id + (f"+{adapter_path}" if adapter_path else "")
        self._gen: object | None = None

    def load(self) -> None:
        from ftl.inference import HFGenerator

        self._gen = HFGenerator(self.model_id, self.adapter_path)

    def generate(self, prompts: list[str], max_new_tokens: int) -> list[GenOutput]:
        from ftl.inference import HFGenerator

        if not isinstance(self._gen, HFGenerator):
            raise RuntimeError("engine not loaded")
        return self._gen.generate(prompts, max_new_tokens)
