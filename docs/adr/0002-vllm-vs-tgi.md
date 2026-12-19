# ADR 0002: vLLM for GPU serving, FastAPI + transformers as CPU fallback

**Status:** Accepted

## Context
The fine-tuned adapter must be served behind an HTTP API with high throughput on a GPU, and
must also be runnable on a laptop / in CI without a GPU.

## Options
1. **vLLM** - PagedAttention KV-cache management, continuous batching, OpenAI-compatible
   server, multi-LoRA serving, Prometheus metrics.
2. **Hugging Face TGI** - similar feature set (continuous batching, LoRA adapters,
   OpenAI-compatible messages API), Rust router.
3. **SGLang / TensorRT-LLM** - very fast, but more specialised setup (TRT-LLM needs an engine
   build per model/GPU).
4. Hand-rolled FastAPI + `model.generate()`.

## Decision
vLLM for GPU serving; a small FastAPI + transformers server as the CPU fallback and for tests.

## Rationale
* OpenAI-compatible `/v1/completions` means our eval and load-test clients work unchanged
  against vLLM and our own server.
* Multi-LoRA on one base model: many task adapters share one GPU.
* Broad model support and the largest community; TGI is a reasonable alternative and the
  choice is reversible because clients only depend on the OpenAI-compatible API.
* A hand-rolled server cannot match continuous batching on a GPU, but on CPU (where the
  bottleneck is raw matmul throughput) a simple micro-batcher is adequate and dependency-light.

## Consequences
* (+) Same client code for both backends; swapping vLLM for TGI/SGLang is a deployment change.
* (-) Two serving code paths to keep consistent; mitigated by the shared prompt function and by
  evaluating through the HTTP API (`--predictor openai`) rather than only in-process.
* (-) vLLM images are large and CUDA-version-specific; pin the image tag/digest.
