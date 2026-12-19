"""Pluggable experiment tracking.

``JsonTracker`` (default) writes ``params.json`` and ``metrics.jsonl`` into
``runs/<run_name>/`` - zero dependencies, diff-able, good enough for CI.
``MLflowTracker`` forwards the same calls to MLflow when the ``[mlflow]``
extra is installed. Training code only sees the :class:`Tracker` protocol.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Protocol

from ftl.train.config import TrackingSettings


class Tracker(Protocol):
    def log_params(self, params: dict[str, Any]) -> None: ...
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None: ...
    def close(self) -> None: ...


class NullTracker:
    def log_params(self, params: dict[str, Any]) -> None:
        return None

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        return None

    def close(self) -> None:
        return None


class JsonTracker:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._metrics = (self.run_dir / "metrics.jsonl").open("a", encoding="utf-8")

    def log_params(self, params: dict[str, Any]) -> None:
        path = self.run_dir / "params.json"
        existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        path.write_text(json.dumps(existing | params, indent=2, default=str), encoding="utf-8")

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        record = {"ts": round(time.time(), 3), "step": step, **metrics}
        self._metrics.write(json.dumps(record) + "\n")
        self._metrics.flush()

    def close(self) -> None:
        self._metrics.close()


class MLflowTracker:  # pragma: no cover - exercised only with the [mlflow] extra
    def __init__(self, settings: TrackingSettings, run_name: str) -> None:
        import mlflow

        if settings.mlflow_tracking_uri:
            mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.experiment)
        self._mlflow = mlflow
        self._run = mlflow.start_run(run_name=run_name)

    def log_params(self, params: dict[str, Any]) -> None:
        self._mlflow.log_params({k: str(v)[:500] for k, v in params.items()})

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        self._mlflow.log_metrics(metrics, step=step)

    def close(self) -> None:
        self._mlflow.end_run()


def make_tracker(settings: TrackingSettings, run_name: str) -> Tracker:
    if settings.backend == "none":
        return NullTracker()
    if settings.backend == "mlflow":
        return MLflowTracker(settings, run_name)
    return JsonTracker(Path(settings.run_dir) / run_name)
