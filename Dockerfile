# syntax=docker/dockerfile:1.7
# CPU inference server (FastAPI + transformers + LoRA adapter).
# GPU serving uses the upstream vLLM image instead - see docker-compose.yml / deploy/k8s.

# ---- build stage: resolve and install deps into a venv once ----
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /build
# CPU-only torch first, from the PyTorch CPU index (~200 MB instead of multi-GB CUDA wheels).
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY ftl ./ftl
RUN pip install ".[ml]"

# ---- runtime stage: venv + code only, non-root ----
FROM python:3.12-slim AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PATH=/opt/venv/bin:$PATH \
    HF_HOME=/home/app/.cache/huggingface \
    FTL_ENV=prod FTL_ENGINE=hf FTL_MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct
RUN useradd --create-home --uid 10001 app
COPY --from=builder /opt/venv /opt/venv
WORKDIR /srv
COPY ftl ./ftl
USER app
EXPOSE 8000
# Liveness only; orchestrators should gate traffic on /readyz (model loaded).
HEALTHCHECK --interval=15s --timeout=3s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/healthz').status==200 else 1)"
CMD ["uvicorn", "--factory", "ftl.serve.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
