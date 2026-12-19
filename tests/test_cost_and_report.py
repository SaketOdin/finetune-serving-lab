from __future__ import annotations

import json
from pathlib import Path

import pytest

from ftl.cost.calculator import (
    API_PRICES,
    ApiInputs,
    SelfHostedInputs,
    api_cost_per_1k,
    breakeven_requests_per_month,
    main,
    self_hosted_cost_per_1k,
)
from ftl.eval.report import render_report


def test_api_prices_match_published_inputs() -> None:
    assert API_PRICES["claude-opus-5-5"] == (4.00, 20.00)
    assert API_PRICES["claude-haiku-5-5"] == (0.10, 0.50)


def test_api_cost_formula() -> None:
    # 1000 requests x (1000 in * $4/M + 100 out * $20/M) = 1000 x $0.006 = $6
    assert api_cost_per_1k(ApiInputs(4.0, 20.0, 1000, 100)) == pytest.approx(6.0)


def test_self_hosted_cost_formula() -> None:
    # $3.60/h at 10 req/s fully utilised = 36,000 req/h -> $0.10 per 1K
    assert self_hosted_cost_per_1k(SelfHostedInputs(3.6, 10.0)) == pytest.approx(0.1)
    # half utilisation doubles the unit cost
    assert self_hosted_cost_per_1k(SelfHostedInputs(3.6, 10.0, utilization=0.5)) == pytest.approx(0.2)
    assert self_hosted_cost_per_1k(SelfHostedInputs(3.6, 10.0, n_gpus=2)) == pytest.approx(0.2)


def test_breakeven() -> None:
    # $1/h * 730h = $730/month; API at $1 per 1K -> 730K requests/month
    assert breakeven_requests_per_month(1.0, 1, 1.0) == pytest.approx(730_000)
    assert breakeven_requests_per_month(1.0, 1, 0.0) == float("inf")


@pytest.mark.parametrize("kwargs", [
    {"gpu_hourly_usd": 1, "throughput_rps": 0},
    {"gpu_hourly_usd": 1, "throughput_rps": 1, "utilization": 0},
    {"gpu_hourly_usd": 1, "throughput_rps": 1, "utilization": 1.5},
])
def test_invalid_inputs(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        SelfHostedInputs(**kwargs)  # type: ignore[arg-type]


def _result(name: str, tokens: tuple[float, float] = (300, 60)) -> dict[str, object]:
    return {
        "name": name, "model": "m", "split": "test", "where": "unit test",
        "metrics": {"n": 2, "json_valid_rate": 1.0, "schema_valid_rate": 1.0, "exact_match_rate": 0.5,
                    "micro_f1": 0.9, "per_field_accuracy": {"priority": 0.5}},
        "latency_s": {"p50": 0.1, "p95": 0.2, "mean": 0.12},
        "tokens": {"mean_input": tokens[0], "mean_output": tokens[1]}, "errors": 0,
    }


def test_cost_cli_reads_measured_tokens(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "claude.json"
    f.write_text(json.dumps(_result("claude", (500, 80))), encoding="utf-8")
    assert main(["--gpu-hourly-usd", "1.0", "--throughput-rps", "10", "--api-model", "claude-haiku-5-5",
                 "--from-eval", str(f)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["api"]["usd_per_1k_requests"] == pytest.approx((500 * 0.10 + 80 * 0.50) / 1e3)
    assert out["self_hosted"]["usd_per_1k_requests"] == pytest.approx(1.0 / 36_000 * 1000, rel=1e-4)


def test_report_renders_all_systems() -> None:
    md = render_report([_result("base"), _result("finetuned")])
    assert "| base |" in md and "| finetuned |" in md and "50.0%" in md and "unit test" in md
