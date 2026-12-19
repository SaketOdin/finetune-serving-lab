# Interview guide

Likely questions about this project, with answers grounded in what the code does. Where an
answer quotes a number, it is either a formula or a number measured in this repo (see README
"Results"); nothing here is a made-up benchmark.

---

## 1. Walk me through the project in two minutes.

A narrow extraction task (support ticket -> 7-field JSON) solved three ways: a frontier API
(Claude with JSON-schema structured output), a small open model (Qwen2.5-0.5B/1.5B) fine-tuned
with LoRA/QLoRA, and a regex floor. One harness scores all of them with the same metrics
(JSON validity, schema validity, per-field exact match, micro-F1, all-fields exact match).
The adapter is served by vLLM on GPU or by a FastAPI/transformers server on CPU, both
OpenAI-compatible, so the same eval and load-test clients hit either. A cost calculator turns
measured throughput and measured token counts into $/1K requests. Data is generated
deterministically and split by held-out template so evaluation isn't leaked.

---

## 2. LoRA

**Q: What does LoRA actually do?**
For a frozen weight `W ∈ R^{d×k}`, learn `ΔW = B·A` with `B ∈ R^{d×r}`, `A ∈ R^{r×k}`,
`r ≪ min(d,k)`. Forward pass: `h = W·x + (alpha/r)·B·A·x`. `A` is initialised randomly, `B` to
zero, so training starts exactly at the base model. Only `A` and `B` get gradients and
optimizer state.

**Q: How many parameters?** Per adapted matrix `r·(d+k)` instead of `d·k`. For a 896×896
projection (Qwen2.5-0.5B hidden size) at r=16: 16·1792 = 28,672 vs 802,816 - about 3.6%. The
trainer logs exact `trainable_params` / `total_params` per run (e.g. the tiny CPU smoke model:
1,024 trainable of 1,033,296).

**Q: What are rank and alpha?** `r` is the capacity of the update; `alpha/r` scales it.
Holding `alpha/r` fixed when changing `r` keeps the update magnitude (and a sensible learning
rate) roughly stable - that's why configs use `alpha = 2r`. rsLoRA scales by `alpha/sqrt(r)`
instead, which keeps learning stable at higher ranks (`lora.use_rslora` in config).
The config validator rejects `alpha > 16·r` as a likely typo.

**Q: Which modules do you target?** Attention projections (`q,k,v,o`) at minimum; adding the
MLP (`gate, up, down`) usually helps for behaviour/format changes at small extra cost. The GPU
configs target all seven; the CPU config targets attention only to keep it fast.

**Q: Why does it work at all?** Empirically, fine-tuning updates have low intrinsic rank -
adapting a pretrained model to a narrow task doesn't need a full-rank change.

**Q: Inference overhead?** None after merging: `W' = W + (alpha/r)·B·A`. The CPU server merges
(`merge_and_unload`). vLLM keeps adapters separate so it can serve many adapters on one base
(small per-request overhead, big memory win).

---

## 3. QLoRA

**Q: What is QLoRA?** LoRA where the frozen base is stored in 4-bit **NF4** (a data type whose
quantization levels are quantiles of a normal distribution, matching how weights are
distributed), with **double quantization** (the per-block scale factors are themselves
quantized) and **paged optimizers** to survive memory spikes. Weights are dequantized to bf16
on the fly for each matmul; gradients flow through them into the bf16 LoRA weights.

**Q: Trade-offs?** ~4x less memory for base weights, so bigger models fit on one GPU; slower
steps (dequant overhead); slight quality ceiling from quantization error. In this repo it is
`quant.load_in_4bit: true` and the config refuses it on CPU (bitsandbytes 4-bit needs CUDA).

**Q: Why `prepare_model_for_kbit_training`?** Casts norms/head to fp32 for stability, enables
input grads so gradient checkpointing works with a frozen quantized base.

---

## 4. Training details

**Q: What loss do you train on?** Completion-only: prompt tokens get label `-100`, so the
loss covers only the JSON answer + EOS (`ftl/train/sft_data.py`). Training on the prompt
wastes capacity on reproducing the instruction and dilutes the signal for short targets.

**Q: Why append EOS?** So the model learns to stop. Without it, generation runs to
`max_new_tokens`, inflating latency and cost; the server and metrics also extract only the
first JSON object defensively.

**Q: Truncation?** Truncate the *prompt from the left*, never the target; an example that
can't fit its target raises rather than silently training on a cut-off answer.

**Q: How do you pick the learning rate / epochs?** LoRA tolerates higher LR than full FT
(1e-4 to 3e-4 typical). Small datasets overfit fast: watch val loss (`eval_steps`) and, more
importantly, the task metric on the val split; pick the checkpoint by task metric.

**Q: Chat template or plain prompt?** This repo uses one plain instruction format everywhere
so vLLM's `/v1/completions` gets byte-identical input to training. Using the model's chat
template is fine too - the rule is *identical formatting at train and serve time*.

---

## 5. Catastrophic forgetting

**Q: Does fine-tuning destroy general ability?** It can: full FT on a narrow dataset shifts
weights toward the task and degrades unrelated capabilities. Mitigations: LoRA (frozen base,
low-rank update, and you can always unload the adapter), low LR / few epochs, mixing in
general instruction data, and *measuring* it with a held-out general benchmark if the model
must stay general. For a single-purpose extractor behind an API, forgetting matters less - the
adapter is only used for this task, and the base model remains available without it.

---

## 6. Evaluation and leakage

**Q: How do you avoid eval leakage with synthetic data?** Three layers:
1. **Dedup before splitting** on a normalized key (case/whitespace/punctuation-insensitive)
   so near-identical rows can't land in train and test.
2. **Template-held-out split**: every row carries its template id; one template per category
   is held out for val and another for test, so test phrasings were never seen in training.
   A row-level random split is available (`--split-strategy random`) and is easier.
3. The test split is never used for checkpoint or hyper-parameter selection - that's val.

Also: don't let the same LLM generate *and* grade; check generated labels are verbatim spans
of the text (our grounding check drops hallucinated labels).

**Q: Why several metrics?** JSON-valid rate catches format failures (a base model's typical
failure). Per-field accuracy shows *where* it fails (priority defaults vs copy-spans). Micro-F1
penalises hallucinated values for fields that should be null. All-fields exact match is what a
downstream automation cares about.

**Q: The regex baseline scores well - is that a problem?** It's a finding, not a problem: the
templated test set is regular enough for rules, so it is not where an LLM earns its keep. The
value of a fine-tuned model shows on messier, more varied text (e.g. the optional
Claude-generated data, or real tickets). Keeping the floor in the report prevents
over-claiming.

---

## 7. When does fine-tuning beat prompting - and when not?

**Beats prompting when:** the task is narrow and stable; volume is high so per-token API cost
dominates; latency/throughput or data-residency constraints rule out a remote API; you have a
few hundred to a few thousand clean labelled examples (which a frontier model can help create).

**Doesn't when:** the task needs world knowledge or multi-step reasoning; requirements change
often; volume is low (idle GPUs cost money; APIs bill per use); you can't staff training +
serving + monitoring. Also: fine-tuning teaches format/behaviour, not facts - use RAG for
knowledge. Always compare against the *cheapest viable API option* (small tier, low effort,
prompt caching, batch API), not only the flagship model. See [ADR 0003](adr/0003-when-to-finetune.md).

---

## 8. Serving

**Q: Why is vLLM faster than `model.generate()` in a loop?** Continuous batching (new requests
join the running batch at token granularity instead of waiting for the whole batch to finish)
and PagedAttention (KV cache in fixed-size blocks, near-zero fragmentation -> larger
batches fit). Plus CUDA graphs and optimized kernels.

**Q: What does your CPU server do?** A bounded queue feeding a micro-batcher (up to
`max_batch_size` requests or `max_wait_ms`, whichever first), one batched `generate` call in a
worker thread, HTTP 429 with `Retry-After` when the queue is full, `/healthz` vs `/readyz`
split, Prometheus metrics for queue depth, batch size, latency and tokens. The trade-off knob
is `max_wait_ms`: higher = bigger batches and throughput, but adds queueing latency.

**Q: Why left padding for batched generation?** Decoder-only models generate from the last
position; right padding would put pad tokens between the prompt and the new tokens.

**Q: How would you autoscale GPU inference?** On queue depth / requests waiting (KEDA on
`vllm:num_requests_waiting`), not CPU%. Keep min replicas >= 1 (cold start = image pull +
weights download + graph capture, minutes). Use a startup probe so liveness doesn't kill a
loading pod.

---

## 9. Cost

**Q: How do you compare self-hosted vs API cost?**
Self-hosted: `gpu_$/h × n_gpus / (measured_req/s × utilization × 3600) × 1000` per 1K requests.
API: `(in_tokens × in_price + out_tokens × out_price) / 1e6 × 1000`. Token counts come from the
eval results file, throughput from the load test. The hidden variable is **utilization**: a GPU
at 20% average utilization costs 5x per request what the saturated benchmark suggests. And the
engineering/on-call cost of running a model is usually larger than the GPU bill at small scale.
`ftl.cost.calculator` also prints the monthly volume at which an always-on GPU breaks even.

**Q: Is token count comparable across systems?** No - different tokenizers. Each system's cost
uses its own measured tokens.

---

## 10. What would you do next?

* Run the GPU configs and fill the results table; sweep rank (8/16/32) and target modules.
* Add Claude-generated, more diverse tickets (the pipeline and grounding check exist) and real
  anonymised tickets if available; re-measure where rules collapse.
* Constrained decoding (vLLM guided JSON) to drive JSON-valid rate to 100% for the small model.
* Cascade: small model first, schema validation, fall back to Claude on invalid outputs;
  measure the blended cost and quality.
* Sequence packing and TRL once versions stabilise.
