"""Training-side tests.

The tokenisation / tracking tests are torch-free. ``test_cpu_smoke_train`` is
marked ``slow``: it downloads a ~4 MB random-weight Llama from the HF Hub, runs a
few LoRA steps on CPU, saves the adapter, reloads it and generates. It is
skipped when the ``[ml]`` extra is not installed; CI runs it in a dedicated job.
Deselect locally with ``pytest -m "not slow"``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ftl.prompts import render_prompt, render_target
from ftl.train.config import TrackingSettings, load_config
from ftl.train.sft_data import IGNORE_INDEX, build_example, pad_batch
from ftl.train.tracking import JsonTracker, NullTracker, make_tracker

ROW: dict[str, Any] = {"text": "My Orbit router never arrived.", "label": {
    "customer_name": None, "order_id": None, "product": "Orbit router", "issue_category": "shipping",
    "priority": "medium", "refund_requested": False, "contact_email": None}}


class CharTokenizer:
    """One token per character - enough to test masking/truncation logic."""

    bos_token_id = 1
    eos_token = "\x03"

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, Any]:
        return {"input_ids": [ord(c) for c in text]}


def test_build_example_masks_prompt_and_keeps_target() -> None:
    ex = build_example(CharTokenizer(), ROW, max_seq_len=4096)
    target = render_target(ROW["label"]) + "\x03"
    n_prompt = 1 + len(render_prompt(ROW["text"]))
    assert len(ex["input_ids"]) == len(ex["labels"]) == len(ex["attention_mask"]) == n_prompt + len(target)
    assert ex["labels"][:n_prompt] == [IGNORE_INDEX] * n_prompt
    assert ex["labels"][n_prompt:] == [ord(c) for c in target]
    assert ex["input_ids"][0] == 1


def test_build_example_truncates_prompt_not_target() -> None:
    target_len = len(render_target(ROW["label"])) + 1
    ex = build_example(CharTokenizer(), ROW, max_seq_len=target_len + 20)
    assert len(ex["input_ids"]) == target_len + 20
    assert ex["labels"][-target_len:] == [ord(c) for c in render_target(ROW["label"]) + "\x03"]
    with pytest.raises(ValueError):
        build_example(CharTokenizer(), ROW, max_seq_len=10)


def test_pad_batch() -> None:
    feats = [{"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1], "labels": [-100, 6, 7]},
             {"input_ids": [5], "attention_mask": [1], "labels": [5]}]
    out = pad_batch(feats, pad_token_id=0)
    assert out["input_ids"][1] == [5, 0, 0]
    assert out["attention_mask"][1] == [1, 0, 0]
    assert out["labels"][1] == [5, -100, -100]


def test_json_tracker(tmp_path: Path) -> None:
    t = make_tracker(TrackingSettings(backend="json", run_dir=str(tmp_path)), "run1")
    assert isinstance(t, JsonTracker)
    t.log_params({"lr": 1e-4})
    t.log_params({"r": 8})
    t.log_metrics({"loss": 1.5}, step=1)
    t.log_metrics({"loss": 1.2}, step=2)
    t.close()
    assert json.loads((tmp_path / "run1" / "params.json").read_text()) == {"lr": 1e-4, "r": 8}
    lines = [json.loads(x) for x in (tmp_path / "run1" / "metrics.jsonl").read_text().splitlines()]
    assert [x["loss"] for x in lines] == [1.5, 1.2] and lines[1]["step"] == 2
    assert isinstance(make_tracker(TrackingSettings(backend="none"), "x"), NullTracker)


@pytest.mark.slow
def test_cpu_smoke_train(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from ftl.eval.predictors import HFPredictor
    from ftl.train.trainer import train

    cfg = load_config("configs/tiny_cpu.yaml").model_copy(update={
        "output_dir": str(tmp_path / "outputs"),
        "max_steps": 2,
        "tracking": TrackingSettings(backend="json", run_dir=str(tmp_path / "runs")),
    })
    summary = train(cfg)

    adapter = Path(summary["adapter_dir"])
    assert (adapter / "adapter_config.json").exists()
    assert summary["global_steps"] == 2
    assert 0 < summary["trainable_params"] < summary["total_params"]
    assert summary["train_loss"] > 0
    metrics = (tmp_path / "runs" / cfg.run_name / "metrics.jsonl").read_text().splitlines()
    assert any("loss" in json.loads(m) for m in metrics)

    import asyncio

    pred = HFPredictor(cfg.base_model, str(adapter), batch_size=2, max_new_tokens=8, device="cpu")
    outs = asyncio.run(pred.predict(["My router never arrived.", "Refund please."]))
    assert len(outs) == 2 and all(o.input_tokens > 0 for o in outs)
