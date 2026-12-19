"""Runtime settings from environment variables (12-factor), prefix ``FTL_``.

Training hyper-parameters are *not* here: they live in versioned YAML files
(``configs/*.yaml``) validated by :mod:`ftl.train.config`, so every run is
reproducible from a file in git. Env settings cover deploy-time concerns
(serving, the Claude baseline, logging).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="FTL_", extra="ignore")

    env: Literal["dev", "test", "prod"] = "dev"
    service_name: str = "finetune-serving-lab"

    # --- Serving (FastAPI CPU fallback server)
    engine: Literal["hf", "stub"] = "stub"
    model_id: str = "hf-internal-testing/tiny-random-LlamaForCausalLM"
    adapter_path: str | None = None
    served_model_name: str = "ticket-extractor"
    max_new_tokens: int = Field(default=160, ge=1, le=2048)
    max_batch_size: int = Field(default=8, ge=1, le=256)
    max_wait_ms: int = Field(default=10, ge=0, le=1000)
    max_queue: int = Field(default=64, ge=1)
    request_timeout_s: float = Field(default=60.0, gt=0)

    # --- Claude baseline / data generation
    claude_model: str = "claude-opus-5-5"
    claude_effort: Effort = "low"
    claude_max_tokens: int = 4096
    claude_concurrency: int = Field(default=4, ge=1, le=64)


@lru_cache
def get_settings() -> Settings:
    return Settings()
