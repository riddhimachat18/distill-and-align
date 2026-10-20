"""GRPO with verifiable rewards (TRL GRPOTrainer), starting from a base model + optional chain of LoRA adapters.

Research question runs:
  SFT -> GRPO:  python -m src.train_grpo --init_adapter outputs/sft_r16_s0 --out outputs/sft_grpo_s0
  KD  -> GRPO:  python -m src.train_grpo --init_adapter outputs/kd_T2_a0.5_s0 --out outputs/kd_grpo_s0
The init adapter is merged into the base, then a fresh LoRA is trained on top (export/eval take both adapters in order).
Prompts come from data/rl.jsonl (disjoint from val/test). Rewards are first-turn only (see README, limitations).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM

from .common import SYSTEM_PROMPT, read_jsonl, set_seed
from .hf_utils import STUDENT, TEACHER, build_lora_config, count_params, filter_kwargs, load_tokenizer
from .rewards import RULE_REWARDS
from .tools import get_schemas


def build_dataset(tok, path: str, limit: int | None) -> Dataset:
    rows = read_jsonl(path)[:limit]
    recs = []
    for r in rows:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": r["query"]}]
        prompt = tok.apply_chat_template(msgs, tools=get_schemas(r["tools_available"]), tokenize=False, add_generation_prompt=True)
        recs.append({"prompt": prompt, "gold_calls_json": json.dumps(r["gold_calls"]), "category": r["category"], "query": r["query"]})
    return Dataset.from_list(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=STUDENT)
    ap.add_argument("--init_adapter", action="append", default=[], help="adapter(s) merged into the base first (in order)")
    ap.add_argument("--data", default="data/rl.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.02, help="KL coefficient (0 disables the reference model)")
    ap.add_argument("--num_generations", type=int, default=8)
    ap.add_argument("--max_completion_length", type=int, default=256)
    ap.add_argument("--max_prompt_length", type=int, default=1536)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default="fp16")
    ap.add_argument("--judge", action="store_true", help="RLAIF: add teacher-judge reward (rule+judge)")
    ap.add_argument("--judge_model", default=TEACHER)
    ap.add_argument("--judge_weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report_to", default="none")
    args = ap.parse_args()

    from peft import PeftModel
    from trl import GRPOConfig, GRPOTrainer

    set_seed(args.seed)
    tok = load_tokenizer(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    for ad in args.init_adapter:
        model = PeftModel.from_pretrained(model, ad).merge_and_unload()
    ds = build_dataset(tok, args.data, args.limit)

    rewards, weights = list(RULE_REWARDS), [1.0, 1.0, 1.0, 1.0]
    if args.judge:
        from .hf_utils import HFGenerator
        from .judge import JudgeReward

        rewards.append(JudgeReward(HFGenerator(args.judge_model, dtype="fp16"), str(Path(args.out) / "judge_log.jsonl")))
        weights.append(args.judge_weight)

    cfg = GRPOConfig(**filter_kwargs(GRPOConfig, dict(
        output_dir=args.out, learning_rate=args.lr, beta=args.beta, num_generations=args.num_generations,
        per_device_train_batch_size=args.num_generations, gradient_accumulation_steps=args.accum,
        max_completion_length=args.max_completion_length, max_prompt_length=args.max_prompt_length,
        temperature=args.temperature, max_steps=args.max_steps, lr_scheduler_type="constant_with_warmup",
        warmup_steps=10, max_grad_norm=1.0, fp16=args.precision == "fp16", bf16=args.precision == "bf16",
        logging_steps=5, save_strategy="no", report_to=args.report_to, seed=args.seed,
        reward_weights=weights, log_completions=True, use_vllm=False, remove_unused_columns=False,
    )))
    trainer = GRPOTrainer(**filter_kwargs(GRPOTrainer, dict(
        model=model, reward_funcs=rewards, args=cfg, train_dataset=ds, processing_class=tok,
        peft_config=build_lora_config(args.r),
    )))
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    Path(args.out, "train_info.json").write_text(json.dumps(
        {"method": "grpo", "args": vars(args), "params": count_params(trainer.model)}, indent=2, default=str))


if __name__ == "__main__":
    main()
