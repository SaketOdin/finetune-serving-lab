"""Batched greedy generation with transformers (+ optional LoRA adapter).

Shared by the evaluation harness and the CPU FastAPI server so both run the
exact same inference code. Requires the ``[ml]`` extra.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class GenOutput:
    text: str
    prompt_tokens: int
    completion_tokens: int


class HFGenerator:
    def __init__(
        self,
        model_id: str,
        adapter_path: str | None = None,
        device: str = "auto",
        merge_adapter: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        tok_source = adapter_path or model_id
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tok_source)
        except (OSError, ValueError):
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.tokenizer.padding_side = "left"  # decoder-only batch generation
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        model: Any = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
            if merge_adapter:
                # Fold B@A into the base weights: zero adapter overhead at inference.
                model = model.merge_and_unload()
        self.model = model.to(self.device).eval()
        self.model_id = model_id
        self.adapter_path = adapter_path

    def generate(self, prompts: list[str], max_new_tokens: int = 160) -> list[GenOutput]:
        import torch

        enc = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        with torch.inference_mode():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        width = enc["input_ids"].shape[1]
        results: list[GenOutput] = []
        for i in range(len(prompts)):
            new_tokens = out[i, width:]
            # Generated tokens up to (not including) padding after EOS.
            results.append(GenOutput(
                text=self.tokenizer.decode(new_tokens, skip_special_tokens=True),
                prompt_tokens=int(enc["attention_mask"][i].sum()),
                completion_tokens=int((new_tokens != self.tokenizer.pad_token_id).sum()),
            ))
        return results
