from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ftl.settings import Settings
from ftl.train.config import TrainConfig, load_config

BASE = {"run_name": "t", "base_model": "m"}


@pytest.mark.parametrize("path", sorted(Path("configs").glob("*.yaml")), ids=lambda p: p.name)
def test_shipped_configs_validate(path: Path) -> None:
    cfg = load_config(path)
    assert cfg.lora.r >= 1 and cfg.effective_batch_size >= 1


def test_defaults_and_derived_values() -> None:
    cfg = TrainConfig.model_validate({**BASE, "per_device_batch_size": 4, "grad_accum_steps": 4})
    assert cfg.effective_batch_size == 16
    assert cfg.lora.scaling == 2.0  # alpha 32 / r 16
    assert cfg.run_output_dir == Path("outputs") / "t"


def test_rslora_scaling() -> None:
    cfg = TrainConfig.model_validate({**BASE, "lora": {"r": 16, "alpha": 32, "use_rslora": True}})
    assert cfg.lora.scaling == pytest.approx(8.0)  # alpha / sqrt(r)


@pytest.mark.parametrize("bad, msg", [
    ({"device": "cpu", "quant": {"load_in_4bit": True}}, "needs a CUDA GPU"),
    ({"device": "cpu", "precision": "bf16"}, "mixed precision"),
    ({"lora": {"r": 2, "alpha": 64}}, "likely a typo"),
    ({"lora": {"r": 0}}, "greater than or equal to 1"),
    ({"lora": {"target_modules": []}}, "at least 1"),
    ({"learning_rate": 0}, "greater than 0"),
    ({"unknown_key": 1}, "Extra inputs are not permitted"),
])
def test_invalid_configs_are_rejected(bad: dict[str, object], msg: str) -> None:
    with pytest.raises(ValidationError, match=msg):
        TrainConfig.model_validate({**BASE, **bad})


def test_settings_env_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FTL_MAX_BATCH_SIZE", "4")
    monkeypatch.setenv("FTL_CLAUDE_EFFORT", "high")
    s = Settings()
    assert s.max_batch_size == 4 and s.claude_effort == "high"
    monkeypatch.setenv("FTL_MAX_BATCH_SIZE", "0")
    with pytest.raises(ValidationError):
        Settings()
