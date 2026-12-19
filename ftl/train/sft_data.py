"""Tokenisation for supervised fine-tuning with completion-only loss.

The loss is computed only on the JSON answer tokens (prompt tokens get label
-100). Training on the prompt as well wastes capacity on copying the
instruction and the ticket, and on short targets like ours it measurably
dilutes the signal. Kept torch-free so it is unit-testable without the ML stack.
"""

from __future__ import annotations

from typing import Any, Protocol

from ftl.prompts import render_prompt, render_target

IGNORE_INDEX = -100


class TokenizerLike(Protocol):
    @property
    def bos_token_id(self) -> int | None: ...
    @property
    def eos_token(self) -> str | None: ...

    def __call__(self, text: str, add_special_tokens: bool = ...) -> Any: ...


def build_example(tokenizer: TokenizerLike, row: dict[str, Any], max_seq_len: int) -> dict[str, list[int]]:
    prompt_ids: list[int] = list(tokenizer(render_prompt(row["text"]), add_special_tokens=False)["input_ids"])
    target = render_target(row["label"]) + (tokenizer.eos_token or "")
    target_ids: list[int] = list(tokenizer(target, add_special_tokens=False)["input_ids"])
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []

    # Truncate the *prompt* from the left if needed so the answer is never cut off.
    budget = max_seq_len - len(bos) - len(target_ids)
    if budget <= 0:
        raise ValueError(f"max_seq_len={max_seq_len} too small for a {len(target_ids)}-token target")
    prompt_ids = prompt_ids[-budget:]

    input_ids = bos + prompt_ids + target_ids
    labels = [IGNORE_INDEX] * (len(bos) + len(prompt_ids)) + target_ids
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def pad_batch(features: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, list[list[int]]]:
    """Right-pad a batch (inputs with pad id, labels with -100, mask with 0)."""
    width = max(len(f["input_ids"]) for f in features)
    out: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for f in features:
        gap = width - len(f["input_ids"])
        out["input_ids"].append(f["input_ids"] + [pad_token_id] * gap)
        out["attention_mask"].append(f["attention_mask"] + [0] * gap)
        out["labels"].append(f["labels"] + [IGNORE_INDEX] * gap)
    return out
