"""Torch/Transformers helpers: generation, LoRA config, completion-only tokenisation, collator."""
from __future__ import annotations

import inspect
import warnings
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .common import SPECIAL_STRINGS

STUDENT = "Qwen/Qwen2.5-0.5B-Instruct"
TEACHER = "Qwen/Qwen2.5-3B-Instruct"

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def filter_kwargs(cls, kwargs: dict) -> dict:
    """Drop kwargs a (TRL/Transformers) config class does not accept, with a warning.
    Makes the scripts tolerant to small API drift between library versions."""
    params = set(inspect.signature(cls.__init__).parameters)
    out = {k: v for k, v in kwargs.items() if k in params}
    dropped = sorted(set(kwargs) - set(out))
    if dropped:
        warnings.warn(f"{cls.__name__}: ignoring unsupported args {dropped}")
    return out


def load_tokenizer(path: str):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(path: str, adapters: list[str] | None = None, dtype: str = "fp16", device: str | None = None):
    """Load a causal LM, optionally merging a chain of LoRA adapters (applied in order)."""
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=DTYPES[dtype])
    for ad in adapters or []:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, ad).merge_and_unload()
    if device:
        model.to(device)
    return model.eval()


class HFGenerator:
    """Batched chat generation with per-item tool schemas. Used by gen_data, eval, agent and server."""

    def __init__(self, model_path: str, adapters: list[str] | None = None, dtype: str = "fp16",
                 device: str | None = None, tokenizer_path: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = load_tokenizer(tokenizer_path or model_path)
        self.tok.padding_side = "left"
        self.model = load_model(model_path, adapters, dtype, self.device)

    def render(self, messages: list[dict], tools: list[dict] | None) -> str:
        return self.tok.apply_chat_template(messages, tools=tools or None, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def generate(self, items: list[tuple[list[dict], list[dict] | None]], max_new_tokens: int = 256,
                 temperature: float = 0.0, top_p: float = 0.95, batch_size: int = 16) -> list[str]:
        texts = [self.render(m, t) for m, t in items]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        results: list[str] = [""] * len(texts)
        for s in range(0, len(order), batch_size):
            idx = order[s : s + batch_size]
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            gen_kwargs: dict[str, Any] = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id)
            if temperature > 0:
                gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
            else:
                gen_kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            out = self.model.generate(**enc, **gen_kwargs)
            new = out[:, enc["input_ids"].shape[1]:]
            for i, row in zip(idx, new):
                txt = self.tok.decode(row, skip_special_tokens=False)
                for sp in SPECIAL_STRINGS:
                    txt = txt.replace(sp, "")
                results[i] = txt.strip()
        return results

    def generate_one(self, messages: list[dict], tools: list[dict] | None, **kw) -> str:
        return self.generate([(messages, tools)], **kw)[0]


# ----------------------------------------------------------------------------- LoRA
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]


def build_lora_config(r: int = 16, alpha: int | None = None, targets: str = "all", dropout: float = 0.05):
    from peft import LoraConfig

    return LoraConfig(
        r=r, lora_alpha=alpha if alpha is not None else 2 * r, lora_dropout=dropout,
        target_modules=ATTN if targets == "attn" else ATTN + MLP, task_type="CAUSAL_LM",
    )


def count_params(model) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": trainable, "total": total, "trainable_fraction": trainable / total}


# ----------------------------------------------------------------------------- tokenisation
def tokenize_example(tok, messages: list[dict], tools: list[dict] | None, max_len: int = 1536) -> dict | None:
    """Tokenise a full trajectory; labels are -100 everywhere except assistant turns (completion-only loss).
    Returns None if the example cannot be segmented consistently or exceeds max_len."""
    ids: list[int] = []
    labels: list[int] = []
    prev = ""
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prefix = tok.apply_chat_template(messages[:i], tools=tools or None, tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(messages[: i + 1], tools=tools or None, tokenize=False)
        if not (prefix.startswith(prev) and full.startswith(prefix)):
            return None
        p_ids = tok(prefix[len(prev):], add_special_tokens=False)["input_ids"]
        a_ids = tok(full[len(prefix):], add_special_tokens=False)["input_ids"]
        ids += p_ids + a_ids
        labels += [-100] * len(p_ids) + a_ids
        prev = full
    if not ids or len(ids) > max_len or all(l == -100 for l in labels):
        return None
    return {"input_ids": ids, "labels": labels}


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        L = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), L), self.pad_id, dtype=torch.long)
        lab = torch.full((len(batch), L), -100, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            lab[i, :n] = torch.tensor(b["labels"])
            att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


def build_sft_dataset(tok, rows: list[dict], max_len: int = 1536) -> tuple[ListDataset, int]:
    from .tools import get_schemas

    out, dropped = [], 0
    for r in rows:
        ex = tokenize_example(tok, r["messages"], get_schemas(r["tools_available"]), max_len)
        if ex is None:
            dropped += 1
        else:
            out.append(ex)
    return ListDataset(out), dropped
