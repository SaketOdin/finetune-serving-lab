# ADR 0003: When to fine-tune vs. prompt a frontier model

**Status:** Accepted (as a decision procedure, applied per task)

## Context
"Should we fine-tune?" is usually asked too early. Fine-tuning adds a data pipeline, training
infra, an eval harness, a serving stack and on-call - a permanent cost.

## Decision procedure
1. **Start with a frontier API + a good prompt + structured outputs.** Measure quality on a
   labelled set. This is also how you bootstrap labels.
2. **Try cheaper API options before training anything:** a smaller model tier (e.g. Claude
   Haiku vs Opus), lower effort, prompt caching for the static instructions, batch API for
   offline work. Re-measure.
3. **Consider fine-tuning a small model only if at least one holds:**
   * Volume is high and steady enough that per-token API cost dominates (run
     `ftl.cost.calculator` with *measured* throughput and token counts).
   * Latency/throughput requirements a network round-trip can't meet (on-device, edge, tight
     p99 budgets).
   * Data residency / air-gapped requirements.
   * The task is narrow and stable (fixed schema, fixed label set) - which is exactly when a
     small model can match a large one.
4. **Don't fine-tune when:** the task needs broad world knowledge or reasoning, requirements
   change weekly (each change = relabel + retrain), you lack a few hundred clean labelled
   examples, or volume is low (the GPU sits idle and the API is cheaper).
5. **Fine-tuning teaches format and behaviour, not facts.** For changing knowledge use
   retrieval (RAG), not weights.

## Consequences
* The repo always reports the API baseline next to the fine-tuned model, plus a rule-based
  floor - a fine-tune that can't beat regexes, or that is only marginally cheaper than a small
  API model once ops cost is included, should not ship.
* A cascade is often the real answer: fine-tuned model first, schema validation, fall back to
  the API model on invalid or low-confidence outputs.
