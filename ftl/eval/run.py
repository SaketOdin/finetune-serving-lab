"""CLI: evaluate one system on a data split and write a results JSON.

    # base model vs fine-tuned (local transformers)
    python -m ftl.eval.run --predictor hf --model Qwen/Qwen2.5-0.5B-Instruct --name base
    python -m ftl.eval.run --predictor hf --model Qwen/Qwen2.5-0.5B-Instruct \
        --adapter outputs/qwen2.5-0.5b-lora/adapter --name finetuned
    # a running server (vLLM or the FastAPI server)
    python -m ftl.eval.run --predictor openai --base-url http://localhost:8001 --model ticket-extractor
    # regex/keyword floor baseline (no model)
    python -m ftl.eval.run --predictor rules
    # Claude (skipped with exit code 0 if no credentials are configured)
    python -m ftl.eval.run --predictor claude --name claude-opus-5-5
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import platform
import sys
from pathlib import Path
from statistics import fmean
from typing import Any

from ftl.data.build import DEFAULT_OUT, load_split
from ftl.eval.metrics import aggregate, percentile, score_example
from ftl.eval.predictors import Predictor


async def evaluate(
    predictor: Predictor, rows: list[dict[str, Any]], name: str, where: str, split: str = "test"
) -> dict[str, Any]:
    preds = await predictor.predict([r["text"] for r in rows])
    scores = [score_example(r["label"], p.text) for r, p in zip(rows, preds, strict=True)]
    latencies = [p.latency_s for p in preds if p.error is None]
    return {
        "name": name,
        "predictor": predictor.name,
        "model": predictor.model,
        "split": split,
        "where": where,
        "timestamp": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "metrics": aggregate(scores),
        "errors": sum(1 for p in preds if p.error),
        "latency_s": {
            "mean": fmean(latencies) if latencies else 0.0,
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
        },
        "tokens": {
            "mean_input": fmean(p.input_tokens for p in preds) if preds else 0.0,
            "mean_output": fmean(p.output_tokens for p in preds) if preds else 0.0,
        },
        "examples": [
            {"id": r["id"], "gold": r["label"], "output": p.text, "error": p.error,
             "exact_match": s.exact_match}
            for r, p, s in zip(rows, preds, scores, strict=True)
        ],
    }


def _has_claude_credentials() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    # `ant auth login` profiles live under ~/.config/anthropic; the SDK resolves them itself.
    return (Path.home() / ".config" / "anthropic").exists()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictor", choices=["hf", "openai", "claude", "rules"], required=True)
    p.add_argument("--model", default=None)
    p.add_argument("--adapter", default=None)
    p.add_argument("--base-url", default="http://localhost:8001")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--data-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--name", default=None)
    p.add_argument("--where", default=f"local {platform.system()} {platform.machine()}",
                   help="free-text label of the hardware this ran on (goes into the report)")
    p.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = p.parse_args(argv)

    rows = load_split(args.split, args.data_dir)[: args.limit]
    predictor: Predictor
    if args.predictor == "hf":
        from ftl.eval.predictors import HFPredictor

        if not args.model:
            p.error("--model is required for --predictor hf")
        predictor = HFPredictor(args.model, args.adapter, args.batch_size, args.max_new_tokens)
    elif args.predictor == "rules":
        from ftl.eval.predictors import RulesPredictor

        predictor = RulesPredictor()
    elif args.predictor == "openai":
        from ftl.eval.predictors import OpenAICompatPredictor

        predictor = OpenAICompatPredictor(args.base_url, args.model or "ticket-extractor",
                                          max_tokens=args.max_new_tokens)
    else:
        if not _has_claude_credentials():
            print("skipping Claude baseline: no ANTHROPIC_API_KEY or `ant auth login` profile",
                  file=sys.stderr)
            return 0
        from ftl.claude import make_client
        from ftl.eval.predictors import ClaudePredictor
        from ftl.settings import get_settings

        s = get_settings()
        predictor = ClaudePredictor(make_client(), args.model or s.claude_model, s.claude_effort,
                                    s.claude_max_tokens, s.claude_concurrency)

    name = args.name or predictor.name
    result = asyncio.run(evaluate(predictor, rows, name=name, where=args.where, split=args.split))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{name}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    m = result["metrics"]
    print(json.dumps({"out": str(out), "n": m["n"], "json_valid_rate": m.get("json_valid_rate"),
                      "exact_match_rate": m.get("exact_match_rate"), "micro_f1": m.get("micro_f1"),
                      "latency_p50_s": result["latency_s"]["p50"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
