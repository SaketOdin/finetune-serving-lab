"""CLI: build the dataset.

    python -m ftl.data.build                       # deterministic templated data -> data/tickets
    python -m ftl.data.build --claude-batches 6    # + Claude-generated rows (needs credentials)
    python -m ftl.data.build --check               # verify committed files match a fresh build
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from ftl.data.clean import SplitStrategy, clean_rows, label_stats, split_rows
from ftl.data.templated import generate_raw

DEFAULT_OUT = Path("data/tickets")


def build(
    seed: int = 13,
    n_per_template: int = 20,
    strategy: SplitStrategy = "template",
    extra_rows: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    raw = generate_raw(n_per_template=n_per_template, seed=seed) + (extra_rows or [])
    rows, report = clean_rows(raw)
    splits = split_rows(rows, strategy=strategy, seed=seed)
    stats: dict[str, Any] = {
        "generator": {"seed": seed, "n_per_template": n_per_template, "split_strategy": strategy},
        "cleaning": report.as_dict(),
        "splits": {name: label_stats(part) for name, part in splits.items()},
        "held_out_templates": {
            name: sorted({r["template_id"] for r in part}) for name, part in splits.items() if name != "train"
        },
    }
    return splits, stats


def _dump_jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def render_files(splits: dict[str, list[dict[str, Any]]], stats: dict[str, Any]) -> dict[str, str]:
    files = {f"{name}.jsonl": _dump_jsonl(rows) for name, rows in splits.items()}
    files["stats.json"] = json.dumps(stats, indent=2, sort_keys=True) + "\n"
    return files


def load_split(name: str, data_dir: Path = DEFAULT_OUT) -> list[dict[str, Any]]:
    with (data_dir / f"{name}.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--n-per-template", type=int, default=20)
    p.add_argument("--split-strategy", choices=["template", "random"], default="template")
    p.add_argument("--claude-batches", type=int, default=0, help="extra Claude-generated batches")
    p.add_argument("--check", action="store_true", help="fail if committed files differ from a rebuild")
    args = p.parse_args(argv)

    extra: list[dict[str, Any]] = []
    if args.claude_batches:
        from ftl.claude import make_client
        from ftl.data.claude_gen import generate_with_claude
        from ftl.settings import get_settings

        extra = asyncio.run(
            generate_with_claude(make_client(), get_settings(), n_batches=args.claude_batches)
        )

    splits, stats = build(args.seed, args.n_per_template, args.split_strategy, extra)
    files = render_files(splits, stats)

    if args.check:
        stale = [n for n, c in files.items()
                 if not (args.out / n).exists() or (args.out / n).read_text(encoding="utf-8") != c]
        if stale:
            print(f"dataset out of date: {stale}; run `python -m ftl.data.build`", file=sys.stderr)
            return 1
        print("dataset up to date")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (args.out / name).write_text(content, encoding="utf-8", newline="\n")
    print(json.dumps({k: v["rows"] for k, v in stats["splits"].items()} | {"cleaning": stats["cleaning"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
