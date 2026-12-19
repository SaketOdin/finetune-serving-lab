"""Prometheus metrics for the inference server."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter("ftl_requests_total", "HTTP inference requests", ["route", "status"])
REQUEST_SECONDS = Histogram(
    "ftl_request_seconds", "End-to-end request latency", ["route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
)
INFERENCE_SECONDS = Histogram(
    "ftl_batch_inference_seconds", "Model forward/generate time per batch",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
)
BATCH_SIZE = Histogram("ftl_batch_size", "Requests per generate() call", buckets=(1, 2, 4, 8, 16, 32, 64))
QUEUE_DEPTH = Gauge("ftl_queue_depth", "Requests waiting for a batch slot")
TOKENS = Counter("ftl_tokens_total", "Tokens processed", ["kind"])
REJECTED = Counter("ftl_rejected_total", "Requests rejected by backpressure", ["reason"])
JSON_VALID = Counter("ftl_extract_json_valid_total", "Extraction outputs by schema validity", ["valid"])
