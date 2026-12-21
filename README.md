# finetune-serving-lab

Fine-tune a small open-weights LLM with **LoRA / QLoRA** for a narrow structured-extraction
task, **serve** it (vLLM on GPU, FastAPI + transformers on CPU), and compare it against a
frontier API model (**Claude**) on **quality, latency and cost** - with one evaluation harness
and a cost calculator fed by measured numbers.

Built to answer the interview question *"have you done anything beyond calling APIs?"* with
code, tests and measurements.

![CI](https://github.com/SaketOdin/finetune-serving-lab/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Highlights

| Area | What's implemented |
|---|---|
| **Task** | Support ticket -> 7-field JSON (names/IDs/emails copied verbatim, category + priority classification, a refund-negation trap) - [`ftl/schema.py`](ftl/schema.py) |
| **Data** | Seeded templated generator (no API key) + optional Claude generator; NFKC/HTML cleaning, schema validation, **grounding check** against hallucinated labels, dedup, **template-held-out split** against leakage; [data card](docs/DATA_CARD.md); CI verifies the shipped dataset is byte-for-byte reproducible |
| **Training** | `transformers.Trainer` + `peft` LoRA, completion-only loss, **QLoRA** (bitsandbytes NF4, double quant) switch, YAML config validated by pydantic, pluggable tracking (JSON lines default, MLflow optional) |
| **Evaluation** | JSON-valid rate, schema-valid rate, all-fields exact match, per-field accuracy, micro P/R/F1 - for base model, fine-tuned model, Claude (skipped without credentials), any OpenAI-compatible server, and a regex floor; Markdown report generator |
| **Serving** | vLLM OpenAI-compatible server with multi-LoRA (docker-compose `gpu` profile, k8s manifest with GPU nodeSelector/tolerations/`nvidia.com/gpu` limits); FastAPI CPU fallback with merged adapter, **dynamic micro-batching**, bounded queue -> 429, `/healthz` + `/readyz`, Prometheus metrics; async load tester |
| **Cost** | `$ / 1K requests` calculator: GPU $/h and measured throughput vs per-token API pricing, plus break-even volume - [docs/COST_MODEL.md](docs/COST_MODEL.md) |
| **Delivery** | Multi-stage non-root Dockerfile (CPU-only torch), docker-compose, k8s, GitHub Actions (ruff, mypy, pytest, CPU smoke-train job, docker build) |

## Pipeline

```mermaid
flowchart LR
    G[Templated generator<br/>seeded, no API key] --> CL
    CG[Claude generator<br/>optional] --> CL
    CL[Clean, validate,<br/>grounding check, dedup] --> SP[Template-held-out<br/>train / val / test]
    SP --> TR[LoRA / QLoRA SFT<br/>transformers + peft]
    TR --> AD[(LoRA adapter)]
    AD --> VL[vLLM<br/>GPU, multi-LoRA]
    AD --> FA[FastAPI + transformers<br/>CPU, micro-batching]
    SP --> EV[Eval harness]
    VL & FA --> EV
    CLA[Claude API<br/>JSON-schema output] --> EV
    RU[Regex floor] --> EV
    EV --> RP[REPORT.md]
    VL & FA --> LT[Load test] --> CO[Cost calculator]
    EV -- measured tokens --> CO
```

Design, serving comparison and failure modes: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** ·
Decisions: [docs/adr](docs/adr) · Interview prep: [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md) ·
[Data card](docs/DATA_CARD.md) · [Model card](docs/MODEL_CARD.md)

## Quick start

### 1. Core (no torch, no API key) - seconds

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m ftl.data.build --check        # shipped dataset == fresh deterministic build
pytest -q -m "not slow"                 # data, metrics, config, Claude (faked), server (stub engine), cost
python -m ftl.eval.run --predictor rules            # regex floor baseline on the test split
uvicorn --factory ftl.serve.app:create_app --port 8001   # stub engine; http://localhost:8001/docs
python -m ftl.serve.loadtest --base-url http://localhost:8001 --requests 200 --concurrency 16
```

### 2. Training on CPU (smoke test, tiny model) - under a minute

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only wheels
pip install -e ".[ml,dev]"
python -m ftl.train.trainer --config configs/tiny_cpu.yaml   # ~4 MB random-weight Llama
pytest -q -m slow                                            # train -> save adapter -> reload -> generate
```

### 3. Real model

```bash
# CPU, one epoch, Qwen2.5-0.5B-Instruct - possible but very slow (see Results)
python -m ftl.train.trainer --config configs/qwen2.5-0.5b_lora_cpu.yaml
# Single GPU: LoRA (bf16) or QLoRA (4-bit, needs `pip install -e ".[ml,qlora]"`)
python -m ftl.train.trainer --config configs/qwen2.5-0.5b_lora.yaml
python -m ftl.train.trainer --config configs/qwen2.5-1.5b_qlora.yaml

# Evaluate base vs fine-tuned vs Claude on the test split, then build the report
python -m ftl.eval.run --predictor hf --model Qwen/Qwen2.5-0.5B-Instruct --name base --where "<your GPU>"
python -m ftl.eval.run --predictor hf --model Qwen/Qwen2.5-0.5B-Instruct \
    --adapter outputs/qwen2.5-0.5b-lora/adapter --name finetuned --where "<your GPU>"
python -m ftl.eval.run --predictor claude --name claude-opus-5-5      # skipped if no credentials
python -m ftl.eval.report reports/*.json -o reports/REPORT.md
```

Claude credentials: `ant auth login` (browser sign-in), or set `ANTHROPIC_API_KEY`. The
baseline uses `claude-opus-5-5` by default (`FTL_CLAUDE_MODEL=claude-haiku-5-5` for the cheap
tier) with adaptive thinking, low effort, JSON-schema structured output and server-side
refusal fallback.

### 4. Serve

```bash
docker compose --profile cpu up --build   # FastAPI + adapter on :8001, Prometheus on :9090
docker compose --profile gpu up           # vLLM + adapter on :8000 (NVIDIA GPU)
python -m ftl.eval.run --predictor openai --base-url http://localhost:8000 --model ticket-extractor
kubectl apply -f deploy/k8s/vllm-gpu.yaml # GPU node pool with the NVIDIA device plugin
```

### 5. Cost

```bash
python -m ftl.cost.calculator --gpu-hourly-usd <your price> --throughput-rps <from loadtest> \
    --utilization 0.3 --api-model claude-haiku-5-5 --from-eval reports/claude-haiku-5-5.json
```

## Results

### Measured so far (local Windows 11 laptop, CPU only, no GPU)

Template-held-out **test** split (115 tickets) unless noted. Full table with per-field accuracy:
[`reports/REPORT.md`](reports/REPORT.md); raw outputs per example are in `reports/*.json`.

| System | Split | JSON valid | Schema valid | All-fields exact match | Micro F1 | Where it ran |
|---|---|---|---|---|---|---|
| Regex + keyword floor (`--predictor rules`) | test | 100.0% | 100.0% | **100.0%** | 1.000 | laptop CPU, no model |
| Regex + keyword floor | val | 100.0% | 100.0% | 66.7% | 0.968 | laptop CPU, no model |
| `Qwen/Qwen2.5-0.5B-Instruct`, **no fine-tuning** | test | 100.0% | 82.6% | **0.0%** | 0.518 | laptop CPU, fp32, batch 16, 128 new tokens |

What these numbers say:

* **The base model can't do the task as specified.** It emits JSON, but wraps it in a code
  fence, invents values for absent fields (`"order_id": "1234567890"`), ignores the "medium
  unless signalled" rule (priority 25.2% correct) and never stops - every output hit the
  128-token cap (mean 128 output tokens), then started an "Expected Output" section. These are
  exactly the behaviours a format-and-rules fine-tune targets (EOS-terminated single-line JSON,
  null for absent fields).
* **The shipped test set is too easy to prove the LLM is needed:** the rule baseline gets
  100% on it, and 66.7% on val, where its name patterns miss two held-out templates (a bare
  name after a sentence, `... Ava Rossi`, or before an email). A new phrasing breaks hand-written rules - the
  generalisation gap a learned model should close. The 100% on test is a property of
  30-template synthetic data, documented in the [data card](docs/DATA_CARD.md), not a result to quote. Use `--claude-batches` (or real
  tickets) for a set where rules break.
* Base-model latency in the JSON report (p50 53 s) is the time for a **batch of 16** on a
  laptop CPU while other work ran - a smoke number, not a serving benchmark.

Serving layer only (stub rule engine, real HTTP via uvicorn, same laptop, 500 requests at
concurrency 32): 500/500 OK, 91.9 req/s, p50 0.316 s / p95 0.409 s, and the Prometheus
batch-size histogram showed 501 requests served in 99 `generate()` calls (~5 per batch),
i.e. the micro-batcher is batching. This measures queueing/HTTP overhead, not model speed.

Training on CPU: the tiny smoke config ran end to end locally (4 LoRA steps, adapter saved,
reloaded and generated; 1,024 trainable of 1,033,296 parameters). The real-model CPU config
(`configs/qwen2.5-0.5b_lora_cpu.yaml`) was started but was too slow on this laptop (two
optimizer steps did not finish in 7.5 min), so there is **no fine-tuned Qwen result yet**.

### Fill in after a GPU run

| System | Hardware | JSON valid | Exact match | Micro F1 | p50 latency | Throughput (req/s @ SLO) | $/1K requests |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B base | _GPU_ | | | | | | |
| Qwen2.5-0.5B + LoRA (`qwen2.5-0.5b_lora.yaml`) | _GPU, vLLM_ | | | | | | |
| Qwen2.5-1.5B + QLoRA (`qwen2.5-1.5b_qlora.yaml`) | _GPU, vLLM_ | | | | | | |
| `claude-opus-5-5` (low effort) | API | | | | | n/a | |
| `claude-haiku-5-5` | API | | | | | n/a | |

Claude rows need credentials (`ant auth login` or `ANTHROPIC_API_KEY`); none were available
when this was built, so the Claude baseline has only been exercised against the offline fake.
The $/1K column comes from `python -m ftl.cost.calculator` with your GPU price and the measured
throughput / token counts.

## Repository layout

```
ftl/
  schema.py, prompts.py     task definition + the single prompt renderer
  data/                     templated + Claude generators, cleaning/dedup/split, build CLI
  train/                    YAML/pydantic config, SFT tokenisation, Trainer + peft, trackers
  eval/                     metrics, predictors (HF, OpenAI-compatible, Claude, rules), runner, report
  serve/                    FastAPI app, micro-batcher, engines, Prometheus metrics, load test
  cost/                     $/1K-requests calculator
  claude.py                 Anthropic SDK wrapper (+ offline fake for tests)
configs/                    training runs (tiny CPU smoke, Qwen CPU, Qwen GPU LoRA, Qwen GPU QLoRA)
data/tickets/               shipped dataset (train/val/test JSONL + stats.json)
reports/                    measured eval results (JSON) + REPORT.md
deploy/                     k8s GPU manifest, Prometheus config
docs/                       architecture, ADRs, interview guide, data/model cards, cost model
```

## How this was built

Designed and directed by Saket Gupta; code largely written with Claude (AI pair-programmer). Every number in this README comes from a
command that was actually run and is labelled with where it ran; GPU results are left blank
until a GPU run produces them.

## Run in a dev container

Needs Docker Desktop and VS Code with the **Dev Containers** extension (or the `devcontainer` CLI).
Open the repo and choose **Reopen in Container**. It installs the dependencies, so the commands below work as-is:

```bash
pytest -q
```

Ports forwarded to your machine: 8000. The same setup is built and tested in CI (`.github/workflows/devcontainer.yml`).

CPU only: training here is slow. Use a GPU machine for real fine-tuning runs.

## License

MIT - see [LICENSE](LICENSE).
