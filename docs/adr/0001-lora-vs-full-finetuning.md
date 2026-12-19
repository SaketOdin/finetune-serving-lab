# ADR 0001: LoRA / QLoRA instead of full fine-tuning

**Status:** Accepted

## Context
We want a small model (0.5B-1.5B) to learn one narrow output format and a handful of labelling
rules. Training must fit a single commodity GPU, adapters must be cheap to version and ship,
and the base model's general ability should stay intact.

## Options
1. Full fine-tuning (update all weights).
2. LoRA: freeze the base, learn a low-rank update `W + (alpha/r)·B·A` on selected projections.
3. QLoRA: LoRA on top of a 4-bit (NF4) quantized frozen base.
4. Prompt-only (few-shot) - covered in [ADR 0003](0003-when-to-finetune.md).

## Decision
LoRA by default (bf16 base on a GPU that fits it); QLoRA when the base does not fit in memory
in bf16. Both are switches in the same YAML config.

## Consequences
* (+) Trainable parameters drop by ~2-3 orders of magnitude (the trainer logs the exact
  count per run), so optimizer state is tiny and a 1.5B model trains on one consumer GPU.
* (+) Adapters are a few MB to tens of MB: versioned like code artefacts, hot-swappable, and
  vLLM can serve many adapters on one base model (`--enable-lora`).
* (+) The frozen base limits catastrophic forgetting compared to full FT.
* (-) Lower capacity than full FT; for large distribution shifts (new language, new domain
  knowledge) full FT or continued pre-training can win.
* (-) QLoRA trades speed for memory: dequantization on every forward pass makes steps slower
  than bf16 LoRA, and quantization error slightly lowers the quality ceiling.
* Rank/alpha/targets are config: start with r=16, alpha=32, all attention + MLP projections;
  try rsLoRA (`alpha/sqrt(r)` scaling) if increasing rank stops helping.
