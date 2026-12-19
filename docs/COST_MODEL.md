# Cost model: self-hosted vs API

The calculator is [`ftl/cost/calculator.py`](../ftl/cost/calculator.py). It deliberately
contains **no conclusions**: you supply your GPU price, measured throughput and measured token
counts, and it does the arithmetic.

## Formulas

**Self-hosted, per 1K requests**

```
cost = gpu_hourly_usd × n_gpus / (throughput_rps × utilization × 3600) × 1000
```

* `gpu_hourly_usd` - what *you* pay (on-demand, reserved, spot: all very different).
* `throughput_rps` - measured with `ftl.serve.loadtest` at a concurrency that meets your
  latency SLO (throughput at unbounded concurrency is not a real operating point).
* `utilization` - fraction of paid hours spent serving at that throughput. Real traffic is
  bursty; an always-on deployment at 20% average load pays 5x the saturated unit cost.

**API, per 1K requests**

```
cost = (input_tokens × input_price_per_M + output_tokens × output_price_per_M) / 1e6 × 1000
```

Token counts per request come from an eval results file (`--from-eval reports/<name>.json`),
i.e. they are measured with that model's tokenizer, including the system prompt and any
thinking tokens billed as output.

**Break-even volume (always-on GPU)**

```
requests_per_month = gpu_hourly_usd × n_gpus × 730 / api_cost_per_1k × 1000
```

## Built-in API prices (USD per million tokens)

| Model | Input | Output | Note |
|---|---|---|---|
| `claude-opus-5-5` | 4.00 | 20.00 | |
| `claude-haiku-5-5` | 0.10 | 0.50 | prompts up to 100K tokens (ours are a few hundred) |

Override with `--api-input-price/--api-output-price`; check current pricing before relying on
these. Prompt caching (cheap reads of the static system prompt) and the batch API (offline,
discounted) both lower the API side further and are not modelled here.

## Usage

```bash
# 1) measure API token usage on the test split (needs credentials)
python -m ftl.eval.run --predictor claude --name claude-haiku-5-5 --model claude-haiku-5-5

# 2) measure self-hosted throughput at your latency target
python -m ftl.serve.loadtest --base-url http://localhost:8000 --model ticket-extractor \
    --requests 500 --concurrency 32

# 3) combine
python -m ftl.cost.calculator --gpu-hourly-usd <your price> --throughput-rps <measured> \
    --utilization 0.3 --api-model claude-haiku-5-5 --from-eval reports/claude-haiku-5-5.json
```

## What the formula leaves out

* Engineering and on-call time to run a model stack (often the dominant cost at low volume).
* Training cost (one-off GPU hours per retrain) and labelling cost.
* Quality differences: a cheaper system with lower exact-match may cost more downstream
  (human review of errors). Compare cost **per correct extraction** using the eval's
  exact-match rate when systems differ in quality.
* Network egress, storage, autoscaling headroom (min replicas), multi-region redundancy.
