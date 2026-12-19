"""Training configuration: YAML file -> validated pydantic model.

Validation catches expensive mistakes *before* a GPU is allocated (e.g. QLoRA
requested on a CPU run, alpha/rank typos, bf16 without CUDA intent).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class LoraSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    r: int = Field(default=16, ge=1, le=512, description="adapter rank")
    alpha: int = Field(default=32, ge=1, description="scaling numerator; effective scale = alpha / r")
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"], min_length=1
    )
    use_rslora: bool = False

    @property
    def scaling(self) -> float:
        return self.alpha / (self.r**0.5 if self.use_rslora else self.r)


class QuantSettings(BaseModel):
    """QLoRA: 4-bit NF4 base weights via bitsandbytes (CUDA only)."""

    model_config = ConfigDict(extra="forbid")

    load_in_4bit: bool = False
    quant_type: Literal["nf4", "fp4"] = "nf4"
    double_quant: bool = True
    compute_dtype: Literal["bfloat16", "float16"] = "bfloat16"


class TrackingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["json", "mlflow", "none"] = "json"
    run_dir: str = "runs"
    mlflow_tracking_uri: str | None = None
    experiment: str = "finetune-serving-lab"


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_name: str
    base_model: str
    device: Literal["cpu", "cuda", "auto"] = "auto"
    data_dir: str = "data/tickets"
    output_dir: str = "outputs"
    max_seq_len: int = Field(default=512, ge=32, le=32768)
    max_train_samples: int | None = Field(default=None, ge=1)
    max_eval_samples: int | None = Field(default=None, ge=1)

    epochs: float = Field(default=3.0, gt=0)
    max_steps: int = Field(default=-1, description="-1 = use epochs")
    learning_rate: float = Field(default=2e-4, gt=0, lt=1)
    per_device_batch_size: int = Field(default=8, ge=1)
    grad_accum_steps: int = Field(default=1, ge=1)
    warmup_steps: int = Field(default=0, ge=0)
    weight_decay: float = Field(default=0.0, ge=0)
    lr_scheduler: Literal["linear", "cosine", "constant"] = "cosine"
    precision: Literal["fp32", "bf16", "fp16"] = "fp32"
    gradient_checkpointing: bool = False
    logging_steps: int = Field(default=10, ge=1)
    eval_steps: int | None = Field(default=None, ge=1)
    seed: int = 13

    lora: LoraSettings = Field(default_factory=LoraSettings)
    quant: QuantSettings = Field(default_factory=QuantSettings)
    tracking: TrackingSettings = Field(default_factory=TrackingSettings)

    @model_validator(mode="after")
    def _check_hardware(self) -> TrainConfig:
        if self.quant.load_in_4bit and self.device == "cpu":
            raise ValueError("QLoRA (quant.load_in_4bit) needs a CUDA GPU; set device: cuda or disable it")
        if self.precision != "fp32" and self.device == "cpu":
            raise ValueError("bf16/fp16 mixed precision is for GPU runs; use precision: fp32 on CPU")
        if self.lora.alpha > 16 * self.lora.r:
            raise ValueError(f"lora.alpha={self.lora.alpha} is >16x rank={self.lora.r}; likely a typo")
        return self

    @property
    def effective_batch_size(self) -> int:
        return self.per_device_batch_size * self.grad_accum_steps

    @property
    def run_output_dir(self) -> Path:
        return Path(self.output_dir) / self.run_name


def load_config(path: str | Path) -> TrainConfig:
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return TrainConfig.model_validate(raw)
