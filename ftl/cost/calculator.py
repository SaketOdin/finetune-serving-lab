"""$/1K requests: self-hosted GPU vs API.

Self-hosted cost is driven by *measured* throughput and *your* GPU price:

    cost_per_1k = gpu_hourly_usd * n_gpus / (throughput_rps * utilization * 3600) * 1000

``utilization`` is the fraction of paid GPU-hours actually serving at the
measured throughput (traffic is bursty; 1.0 = saturated 24/7, which nobody gets).

API cost is driven by tokens per request:

    cost_per_1k = (in_tokens * in_price + out_tokens * out_price) / 1e6 * 1000

Token counts should come from an eval results file (``--from-eval``) so they
are measured, not assumed. Note that Claude and a Qwen model use different
tokenizers, so token counts are per-system.

    python -m ftl.cost.calculator --gpu-hourly-usd 1.20 --throughput-rps 25 --utilization 0.4 \
        --api-model claude-haiku-5-5 --from-eval reports/claude.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

# USD per million tokens. Haiku 5.5 prices apply to prompts up to 100K tokens
# (ours are a few hundred). Check current pricing before relying on these.
API_PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


@dataclass
class SelfHostedInputs:
    gpu_hourly_usd: float
    throughput_rps: float
    utilization: float = 1.0
    n_gpus: int = 1

    def __post_init__(self) -> None:
        bad_util = not 0 < self.utilization <= 1
        if self.gpu_hourly_usd < 0 or self.throughput_rps <= 0 or bad_util or self.n_gpus < 1:
            raise ValueError("need gpu_hourly_usd>=0, throughput_rps>0, 0<utilization<=1, n_gpus>=1")


@dataclass
class ApiInputs:
    input_price_per_m: float
    output_price_per_m: float
    input_tokens_per_request: float
    output_tokens_per_request: float

    def __post_init__(self) -> None:
        if min(self.input_price_per_m, self.output_price_per_m, self.input_tokens_per_request,
               self.output_tokens_per_request) < 0:
            raise ValueError("prices and token counts must be non-negative")


def self_hosted_cost_per_1k(x: SelfHostedInputs) -> float:
    effective_rph = x.throughput_rps * x.utilization * 3600
    return x.gpu_hourly_usd * x.n_gpus / effective_rph * 1000


def api_cost_per_1k(x: ApiInputs) -> float:
    per_request = (x.input_tokens_per_request * x.input_price_per_m
                   + x.output_tokens_per_request * x.output_price_per_m) / 1e6
    return per_request * 1000


def breakeven_requests_per_month(gpu_hourly_usd: float, n_gpus: int, api_cost_per_1k_usd: float,
                                 hours_per_month: float = 730) -> float:
    """Monthly volume above which an always-on GPU deployment is cheaper than the API
    (ignores engineering/ops cost, which is often the bigger number)."""
    if api_cost_per_1k_usd <= 0:
        return float("inf")
    return gpu_hourly_usd * n_gpus * hours_per_month / api_cost_per_1k_usd * 1000


def tokens_from_eval(path: Path) -> tuple[float, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return float(data["tokens"]["mean_input"]), float(data["tokens"]["mean_output"])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu-hourly-usd", type=float, required=True, help="your GPU price (input)")
    p.add_argument("--throughput-rps", type=float, required=True, help="measured (ftl.serve.loadtest)")
    p.add_argument("--utilization", type=float, default=1.0)
    p.add_argument("--n-gpus", type=int, default=1)
    p.add_argument("--api-model", choices=sorted(API_PRICES), default="claude-opus-5-5")
    p.add_argument("--api-input-price", type=float, help="override $/M input tokens")
    p.add_argument("--api-output-price", type=float, help="override $/M output tokens")
    p.add_argument("--from-eval", type=Path, help="eval results JSON with measured API token counts")
    p.add_argument("--input-tokens", type=float, help="API input tokens/request (if no --from-eval)")
    p.add_argument("--output-tokens", type=float, help="API output tokens/request (if no --from-eval)")
    args = p.parse_args(argv)

    if args.from_eval:
        in_tok, out_tok = tokens_from_eval(args.from_eval)
    elif args.input_tokens is not None and args.output_tokens is not None:
        in_tok, out_tok = args.input_tokens, args.output_tokens
    else:
        p.error("give --from-eval or both --input-tokens and --output-tokens")

    in_price, out_price = API_PRICES[args.api_model]
    api = ApiInputs(args.api_input_price or in_price, args.api_output_price or out_price, in_tok, out_tok)
    hosted = SelfHostedInputs(args.gpu_hourly_usd, args.throughput_rps, args.utilization, args.n_gpus)
    api_1k = api_cost_per_1k(api)
    result = {
        "self_hosted": {**asdict(hosted), "usd_per_1k_requests": round(self_hosted_cost_per_1k(hosted), 6)},
        "api": {"model": args.api_model, **asdict(api), "usd_per_1k_requests": round(api_1k, 6)},
        "breakeven_requests_per_month_always_on": round(
            breakeven_requests_per_month(args.gpu_hourly_usd, args.n_gpus, api_1k)),
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
