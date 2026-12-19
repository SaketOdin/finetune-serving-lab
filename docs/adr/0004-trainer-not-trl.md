# ADR 0004: `transformers.Trainer` + custom collator rather than TRL `SFTTrainer`

**Status:** Accepted

## Context
TRL's `SFTTrainer` wraps `Trainer` with dataset formatting, packing and completion-only loss.
Its constructor and config arguments have changed repeatedly across releases (tokenizer vs
processing class, `max_seq_length` vs `max_length`, how completion-only masking is enabled).
At the time of writing the locally installed versions were transformers 5.27 and TRL 1.20.

## Decision
Use the plain `transformers.Trainer` with our own tokenisation (`ftl/train/sft_data.py`) that
masks prompt tokens with `-100`, and a padding collator.

## Consequences
* (+) The loss masking - the part interviewers ask about - is explicit, ~40 lines, and unit
  tested without torch.
* (+) Fewer moving parts across library upgrades; only `Trainer`/`TrainingArguments` and
  `peft` APIs are relied on.
* (-) No sequence packing (TRL supports it). Our samples are short (~150-250 tokens), so
  padding waste is modest; packing would be the first optimisation for longer data.
* Switching to `SFTTrainer` later is local to `ftl/train/trainer.py`.
