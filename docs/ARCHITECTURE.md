# Architecture

## Goal

Answer one practical question with evidence: **for a narrow, high-volume extraction task, does a
small fine-tuned open-weights model beat calling a frontier API - on quality, latency and cost -
and under which conditions?** The repo is the full loop needed to answer it: data -> training ->
evaluation -> serving -> load test -> cost model.

## The task

Support-ticket text in, one JSON object out (schema in [`ftl/schema.py`](../ftl/schema.py)):

| Field | Type | Notes |
|---|---|---|
| `customer_name` | string / null | verbatim span |
| `order_id` | string / null | `ORD-######` |
| `product` | string / null | verbatim span |
| `issue_category` | enum (6) | billing, shipping, technical, account, returns, other |
| `priority` | enum (4) | `medium` unless the customer signals otherwise |
| `refund_requested` | bool | true only for an explicit request ("I don't want a refund" = false) |
| `contact_email` | string / null | verbatim span |

It is checkable (exact-match per field), has a mix of copy-spans, classification and a
negation trap, and is representative of real "LLM as a parser" workloads.

## Components

```mermaid
flowchart TB
    subgraph Data["ftl.data"]
        G[templated.py<br/>seeded generator] --> C[clean.py<br/>normalize, validate,<br/>grounding check, dedup]
        CG[claude_gen.py<br/>optional, Claude] --> C
        C --> S[template-held-out split] --> J[(data/tickets/*.jsonl<br/>+ stats.json)]
    end
    subgraph Train["ftl.train"]
        Y[configs/*.yaml] --> TC[config.py<br/>pydantic validation]
        TC --> TR[trainer.py<br/>transformers Trainer + peft<br/>completion-only loss]
        J --> TR
        TR --> A[(outputs/run/adapter)]
        TR --> T[tracking.py<br/>JSON / MLflow]
    end
    subgraph Eval["ftl.eval"]
        P1[HFPredictor base] --> R[run.py]
        P2[HFPredictor + adapter] --> R
        P3[OpenAICompatPredictor<br/>vLLM or FastAPI] --> R
        P4[ClaudePredictor<br/>JSON-schema output] --> R
        P5[RulesPredictor<br/>floor baseline] --> R
        R --> M[metrics.py] --> RP[report.py<br/>REPORT.md]
    end
    subgraph Serve["serving"]
        V[vLLM GPU<br/>multi-LoRA, continuous batching]
        F[FastAPI CPU<br/>micro-batcher, backpressure]
    end
    A --> V & F
    F & V --> LT[loadtest.py] --> CM[cost/calculator.py]
    R --> CM
```

### One prompt function

`ftl.prompts.render_prompt` is the only place a prompt is built. The trainer, the HF predictor,
the FastAPI server and the vLLM client all call it, and the vLLM path uses `/v1/completions`
(not chat) so the server sees byte-identical input to training. Train/serve prompt skew is one
of the most common silent failures with fine-tuned models.

### Training

* Plain `transformers.Trainer` + `peft` LoRA; a 40-line collator masks prompt tokens to `-100`
  so loss is computed only on the JSON answer (completion-only loss). TRL's `SFTTrainer` does
  the same, but its arguments change between releases - see [ADR 0004](adr/0004-trainer-not-trl.md).
* QLoRA: 4-bit NF4 base weights with double quantization, bf16 compute, via bitsandbytes;
  `prepare_model_for_kbit_training` + gradient checkpointing. Validated as CUDA-only in config.
* Config is YAML -> pydantic (`extra="forbid"`), so a typo'd key fails before a GPU is rented.
* Tracking behind a 3-method protocol: JSON lines by default, MLflow with the extra.

### Evaluation

Every system implements `Predictor.predict(texts) -> [Prediction]` and is scored by the same
metric code. Results are JSON files with a `where` field (hardware label) that the report
generator prints on every row, so numbers from different machines are never silently mixed.

### Serving

| | vLLM (GPU) | FastAPI fallback (CPU) |
|---|---|---|
| Batching | continuous (token-level) batching, PagedAttention KV cache | static micro-batches: up to `max_batch_size`, wait up to `max_wait_ms` |
| LoRA | `--enable-lora --lora-modules name=path`, multiple adapters per base model | adapter merged into base weights at load (`merge_and_unload`) |
| Backpressure | internal scheduler queue | bounded queue -> HTTP 429 + `Retry-After` |
| API | OpenAI-compatible | `/v1/extract` (validated fields) + OpenAI-compatible `/v1/completions` subset |
| Health | `/health` | `/healthz` (liveness), `/readyz` (model loaded) |
| Metrics | `vllm:*` on `/metrics` | `ftl_*` on `/metrics` |

Because both speak `/v1/completions`, the same eval and load-test clients run against either.

### Deployment

* `Dockerfile` - multi-stage, CPU-only torch from the PyTorch CPU index, non-root user,
  healthcheck. Adapters are mounted, never baked in.
* `docker-compose.yml` - `cpu` profile (FastAPI + Prometheus) and `gpu` profile (vLLM +
  Prometheus).
* `deploy/k8s/vllm-gpu.yaml` - GPU node selection (nodeSelector + `nvidia.com/gpu`
  toleration), `nvidia.com/gpu: 1` requests/limits, startup probe for slow model loads,
  `/dev/shm` volume, PVC for adapters, PDB, `Recreate` strategy (no surge GPU needed).

## Scaling and failure modes

| Concern | Approach |
|---|---|
| Throughput | vLLM continuous batching; scale replicas on queue depth (`vllm:num_requests_waiting`) via KEDA rather than CPU% (GPU pods are never CPU-bound) |
| Cold start | model download + CUDA graph capture take minutes: startup probe, pre-pulled weights on a PVC / node-local cache, keep min replicas >= 1 |
| Overload | bounded queues, 429 with `Retry-After`; clients retry with jitter |
| Bad adapter | adapters are versioned artefacts; a canary eval (`ftl.eval.run --predictor openai`) against the new deployment gates promotion |
| Invalid output | `/v1/extract` validates against the schema and reports `valid`; callers can fall back to the API model for invalid rows (cascade) |
| Drift | log a sample of inputs/outputs, re-run eval on fresh labelled samples; JSON-valid rate is exported as a metric |

## What is deliberately simple

* The CPU server uses static micro-batching, not continuous batching - it is a fallback, not
  a vLLM replacement.
* No auth/rate limiting on the inference server: it sits behind an internal gateway (see the
  sibling `llm-gateway` project for that layer).
* Synthetic data. The template-held-out split limits leakage, but real tickets are messier;
  see [DATA_CARD.md](DATA_CARD.md).
