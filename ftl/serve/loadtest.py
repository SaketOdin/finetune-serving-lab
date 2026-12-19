"""Small async load tester for any ``/v1/completions`` server (vLLM or ours).

    python -m ftl.serve.loadtest --base-url http://localhost:8001 --requests 200 --concurrency 16

Prompts are real test-split tickets rendered with the training prompt. Prints
JSON with throughput (req/s, output tok/s) and latency percentiles; feed the
measured ``requests_per_s`` into ``ftl.cost.calculator --throughput-rps``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx

from ftl.data.build import DEFAULT_OUT, load_split
from ftl.eval.metrics import percentile
from ftl.prompts import render_prompt


async def run_load(
    base_url: str, model: str, prompts: list[str], n_requests: int, concurrency: int, max_tokens: int,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/completions"
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    statuses: dict[str, int] = {}
    out_tokens = 0
    own_client = client is None
    http = client or httpx.AsyncClient(timeout=120)

    async def one(i: int) -> None:
        nonlocal out_tokens
        body = {"model": model, "prompt": prompts[i % len(prompts)], "max_tokens": max_tokens,
                "temperature": 0, "stop": ["\n"]}
        async with sem:
            t0 = time.perf_counter()
            try:
                r = await http.post(url, json=body)
                code = str(r.status_code)
                if r.status_code == 200:
                    latencies.append(time.perf_counter() - t0)
                    out_tokens += int(r.json().get("usage", {}).get("completion_tokens", 0))
            except httpx.HTTPError as exc:
                code = type(exc).__name__
            statuses[code] = statuses.get(code, 0) + 1

    start = time.perf_counter()
    try:
        await asyncio.gather(*(one(i) for i in range(n_requests)))
    finally:
        if own_client:
            await http.aclose()
    wall = time.perf_counter() - start
    ok = len(latencies)
    return {
        "requests": n_requests,
        "concurrency": concurrency,
        "ok": ok,
        "statuses": statuses,
        "wall_s": round(wall, 3),
        "requests_per_s": round(ok / wall, 3) if wall else 0.0,
        "output_tokens_per_s": round(out_tokens / wall, 1) if wall else 0.0,
        "latency_s": {"p50": round(percentile(latencies, 50), 4), "p95": round(percentile(latencies, 95), 4),
                      "p99": round(percentile(latencies, 99), 4)},
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://localhost:8001")
    p.add_argument("--model", default="ticket-extractor")
    p.add_argument("--requests", type=int, default=100)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=160)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args(argv)
    prompts = [render_prompt(r["text"]) for r in load_split("test", args.data_dir)]
    result = asyncio.run(run_load(args.base_url, args.model, prompts, args.requests, args.concurrency,
                                  args.max_tokens))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
