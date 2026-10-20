"""Merge one or more LoRA adapters (applied in order) into the base model and save a standalone model.
   python -m src.export --adapter outputs/kd_T2_a0.5_s0 --adapter outputs/kd_grpo_s0 --out export/model
"""
import argparse

import torch

from .hf_utils import STUDENT, load_model, load_tokenizer

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=STUDENT)
    ap.add_argument("--adapter", action="append", default=[])
    ap.add_argument("--out", default="export/model")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    a = ap.parse_args()
    model = load_model(a.base, a.adapter, dtype="fp32")  # merge in fp32, then downcast for storage
    model = model.to({"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype])
    model.save_pretrained(a.out)
    load_tokenizer(a.base).save_pretrained(a.out)
    print("saved", a.out)
