"""LoRA SFT with completion-only loss (plain HF Trainer + PEFT; no TRL dependency for this stage).

Example:  python -m src.train_sft --out outputs/sft_r16_s0 --r 16 --seed 0
Ablations: --r {4,8,16,32} (alpha defaults to 2r), --targets {attn,all}, --frac {0.25,0.5,1.0}
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import Trainer, TrainingArguments

from .common import read_jsonl, set_seed
from .hf_utils import (STUDENT, Collator, DTYPES, build_lora_config, build_sft_dataset, count_params,
                       filter_kwargs, load_tokenizer)


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--model", default=STUDENT)
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=None, help="default 2*r")
    ap.add_argument("--targets", choices=["attn", "all"], default="all")
    ap.add_argument("--frac", type=float, default=1.0, help="fraction of training data to use")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=4, help="per-device batch size")
    ap.add_argument("--accum", type=int, default=8, help="grad accumulation (effective batch = bs*accum)")
    ap.add_argument("--max_len", type=int, default=1536)
    ap.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default="fp16", help="T4: fp16")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report_to", default="none", help="wandb | tensorboard | none")
    ap.add_argument("--run_name", default=None)


def prepare(args):
    """Build (peft_model, tokenizer, train_ds, val_ds, TrainingArguments). Shared by SFT and KD."""
    from peft import get_peft_model

    set_seed(args.seed)
    tok = load_tokenizer(args.model)
    rows = read_jsonl(args.train)
    random.Random(args.seed).shuffle(rows)
    rows = rows[: max(1, int(len(rows) * args.frac))]
    train_ds, d1 = build_sft_dataset(tok, rows, args.max_len)
    val_ds, d2 = build_sft_dataset(tok, read_jsonl(args.val)[:500], args.max_len)
    print(f"train={len(train_ds)} (dropped {d1}) val={len(val_ds)} (dropped {d2})")

    # Student kept in fp32 (only 0.5B -> 2 GB); fp16/bf16 autocast gives speed while avoiding fp16 weight-grad issues.
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, build_lora_config(args.r, args.alpha, args.targets))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    targs = TrainingArguments(**filter_kwargs(TrainingArguments, dict(
        output_dir=args.out, per_device_train_batch_size=args.bs, per_device_eval_batch_size=args.bs,
        gradient_accumulation_steps=args.accum, num_train_epochs=args.epochs, learning_rate=args.lr,
        lr_scheduler_type="cosine", warmup_ratio=0.05, weight_decay=0.0, max_grad_norm=1.0,
        fp16=args.precision == "fp16", bf16=args.precision == "bf16",
        logging_steps=10, eval_strategy="steps", eval_steps=100, save_strategy="no",
        report_to=args.report_to, run_name=args.run_name or Path(args.out).name, seed=args.seed,
        remove_unused_columns=False, dataloader_num_workers=2,
    )))
    return model, tok, train_ds, val_ds, targs


def finish(trainer, model, tok, args, extra: dict) -> None:
    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    info = {"args": vars(args), "params": count_params(model), "final_eval": metrics, **extra}
    Path(args.out, "train_info.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps(info["params"], indent=2), metrics)


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()
    model, tok, train_ds, val_ds, targs = prepare(args)
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=Collator(tok.pad_token_id))
    finish(trainer, model, tok, args, {"method": "sft"})


if __name__ == "__main__":
    main()
