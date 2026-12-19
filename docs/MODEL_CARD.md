# Model card: ticket-extractor LoRA adapters

## Model details

| | |
|---|---|
| Type | LoRA adapter for a causal LM (PEFT), task: support ticket -> 7-field JSON |
| Base models | `Qwen/Qwen2.5-0.5B-Instruct` (CPU and GPU LoRA configs; base-model CPU eval measured, fine-tune not yet run), `Qwen/Qwen2.5-1.5B-Instruct` (GPU QLoRA config). Both IDs checked to exist on the Hugging Face Hub (Apache-2.0 licensed per their model pages - re-check before redistribution). `meta-llama/Llama-3.2-1B` also exists but is gated (needs accepting Meta's licence and `HF_TOKEN`). |
| Method | LoRA (r=8-16, alpha=2r, dropout 0.05) on attention (+ MLP in GPU configs); QLoRA = 4-bit NF4 base + double quant + bf16 compute |
| Training data | [`data/tickets/train.jsonl`](../data/tickets/train.jsonl) - 359 synthetic tickets, see [DATA_CARD.md](DATA_CARD.md) |
| Prompt | plain instruction format from `ftl.prompts.render_prompt`; target is compact single-line JSON + EOS; completion-only loss |
| Configs | [`configs/`](../configs) - every run is reproducible from a YAML file + seed |
| Weights | **not in this repository.** Adapters are written to `outputs/<run>/adapter/` (git-ignored) |

## Intended use

Extracting structured fields from short English support tickets similar to the training
distribution, behind schema validation (`/v1/extract` returns `valid`), ideally with a
fallback to a frontier model for invalid outputs.

## Out of scope

Long or multi-issue tickets, other languages, free-form answering, anything needing world
knowledge. Never use extracted `refund_requested` / `priority` to take irreversible actions
without review.

## Evaluation

Metrics: JSON-valid rate, schema-valid rate, all-fields exact match, per-field accuracy,
micro-F1 over non-null slots - on the template-held-out **test** split. Measured results and
the hardware they ran on are in the README "Results" section and `reports/`. Results for the
GPU configs have not been produced yet.

## Limitations and risks

* Trained only on synthetic, template-generated text; expect a drop on real tickets. A regex
  baseline is strong on this test set, so test-set scores overstate how hard the task is.
* Small models can emit invalid JSON or hallucinate values for absent fields; schema
  validation catches the former, not the latter (a plausible but wrong order ID validates).
* Biases of the base model are inherited; names in the data are a small fixed pool.
