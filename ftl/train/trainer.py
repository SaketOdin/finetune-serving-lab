"""LoRA / QLoRA fine-tuning entry point.

    python -m ftl.train.trainer --config configs/tiny_cpu.yaml          # CPU smoke run (~seconds)
    python -m ftl.train.trainer --config configs/qwen2.5-0.5b_lora.yaml # single GPU

Uses the plain ``transformers.Trainer`` with a completion-only-loss collator
(see :mod:`ftl.train.sft_data`) and ``peft`` adapters. TRL's ``SFTTrainer``
would also work, but its argument surface changes between releases; the
Trainer + our 40-line collator keeps the moving parts visible and stable.
Requires the ``[ml]`` extra (and ``[qlora]`` + CUDA for 4-bit).
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

from ftl.data.build import load_split
from ftl.log import configure_logging, get_logger
from ftl.train.config import TrainConfig, load_config
from ftl.train.sft_data import build_example, pad_batch
from ftl.train.tracking import Tracker, make_tracker

log = get_logger(__name__)


def _resolve_device(cfg: TrainConfig) -> str:
    import torch

    if cfg.device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("config asks for device=cuda but CUDA is not available")
    return cfg.device


def load_model_and_tokenizer(cfg: TrainConfig, device: str) -> tuple[Any, Any]:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {}
    if cfg.quant.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.quant.quant_type,
            bnb_4bit_use_double_quant=cfg.quant.double_quant,
            bnb_4bit_compute_dtype=getattr(torch, cfg.quant.compute_dtype),
        )
        kwargs["device_map"] = {"": 0}
    elif cfg.precision == "bf16":
        kwargs["dtype"] = torch.bfloat16
    elif cfg.precision == "fp16":
        kwargs["dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **kwargs)
    if cfg.quant.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.gradient_checkpointing)
    elif cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    lora = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
        use_rslora=cfg.lora.use_rslora,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    if not cfg.quant.load_in_4bit and device == "cuda":
        model = model.to("cuda")
    return model, tokenizer


def count_parameters(model: Any) -> dict[str, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable_params": trainable, "total_params": total}


def _make_collator(pad_token_id: int) -> Any:
    import torch

    def collate(features: list[dict[str, list[int]]]) -> dict[str, Any]:
        return {k: torch.tensor(v, dtype=torch.long) for k, v in pad_batch(features, pad_token_id).items()}

    return collate


def _tracker_callback(tracker: Tracker) -> Any:
    from transformers import TrainerCallback

    class _Forward(TrainerCallback):
        def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None,
                   **kwargs: Any) -> None:
            numeric = {k: float(v) for k, v in (logs or {}).items() if isinstance(v, int | float)}
            if numeric:
                tracker.log_metrics(numeric, step=state.global_step)

    return _Forward()


def train(cfg: TrainConfig) -> dict[str, Any]:
    from transformers import Trainer, TrainingArguments, set_seed

    set_seed(cfg.seed)
    device = _resolve_device(cfg)
    if cfg.quant.load_in_4bit and device != "cuda":
        raise RuntimeError("QLoRA requires CUDA")

    data_dir = Path(cfg.data_dir)
    train_rows = load_split("train", data_dir)[: cfg.max_train_samples]
    val_rows = load_split("val", data_dir)[: cfg.max_eval_samples]

    model, tokenizer = load_model_and_tokenizer(cfg, device)
    train_ds = [build_example(tokenizer, r, cfg.max_seq_len) for r in train_rows]
    val_ds = [build_example(tokenizer, r, cfg.max_seq_len) for r in val_rows]

    out_dir = cfg.run_output_dir
    tracker = make_tracker(cfg.tracking, cfg.run_name)
    params = count_parameters(model)
    tracker.log_params({
        **cfg.model_dump(mode="json"),
        **params,
        "device": device,
        "train_rows": len(train_ds),
        "val_rows": len(val_ds),
        "python": platform.python_version(),
    })
    log.info("model_ready", device=device, **params, train_rows=len(train_ds), val_rows=len(val_ds))

    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.per_device_batch_size,
        per_device_eval_batch_size=cfg.per_device_batch_size,
        gradient_accumulation_steps=cfg.grad_accum_steps,
        warmup_steps=cfg.warmup_steps,
        weight_decay=cfg.weight_decay,
        lr_scheduler_type=cfg.lr_scheduler,
        bf16=cfg.precision == "bf16",
        fp16=cfg.precision == "fp16",
        logging_steps=cfg.logging_steps,
        eval_strategy="steps" if cfg.eval_steps else "no",
        eval_steps=cfg.eval_steps,
        save_strategy="no",
        report_to="none",
        use_cpu=device == "cpu",
        seed=cfg.seed,
        remove_unused_columns=False,
        dataloader_pin_memory=device == "cuda",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds or None,
        data_collator=_make_collator(tokenizer.pad_token_id),
        callbacks=[_tracker_callback(tracker)],
    )

    start = time.perf_counter()
    result = trainer.train()
    train_seconds = time.perf_counter() - start
    eval_metrics = trainer.evaluate() if val_ds else {}

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "run_name": cfg.run_name,
        "base_model": cfg.base_model,
        "device": device,
        "adapter_dir": str(adapter_dir),
        "train_loss": float(result.training_loss),
        "eval_loss": float(eval_metrics["eval_loss"]) if "eval_loss" in eval_metrics else None,
        "global_steps": int(result.global_step),
        "train_seconds": round(train_seconds, 2),
        **params,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tracker.log_metrics({k: v for k, v in summary.items() if isinstance(v, float)}, step=result.global_step)
    tracker.close()
    log.info("training_done", **summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="LoRA/QLoRA fine-tuning")
    p.add_argument("--config", required=True)
    p.add_argument("--max-steps", type=int, default=None, help="override config (smoke tests)")
    args = p.parse_args(argv)
    configure_logging()
    cfg = load_config(args.config)
    if args.max_steps is not None:
        cfg = cfg.model_copy(update={"max_steps": args.max_steps})
    print(json.dumps(train(cfg), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
