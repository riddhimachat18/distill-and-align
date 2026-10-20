#!/usr/bin/env bash
# Full pipeline for the main configuration (3 seeds). Run stage by stage if you prefer; each command is resumable/independent.
set -euo pipefail
SEEDS="${SEEDS:-0 1 2}"
E="python -m src.eval run"

# 1. data (teacher on GPU; resumable) + data card
python -m src.gen_data --n 6000 --heldout_n 600

# 2. baselines
for split in test_seen test_heldout_tools; do
  $E --model Qwen/Qwen2.5-0.5B-Instruct --name base --split $split
  $E --model Qwen/Qwen2.5-3B-Instruct   --name teacher --split $split
done

for s in $SEEDS; do
  # 3. LoRA SFT   4. KD (T=2, alpha=0.5)
  python -m src.train_sft --out outputs/sft_s$s --seed $s --report_to wandb
  python -m src.train_kd  --out outputs/kd_s$s  --seed $s --T 2 --kd_alpha 0.5 --report_to wandb
  # 5. GRPO on top of each
  python -m src.train_grpo --init_adapter outputs/sft_s$s --out outputs/sft_grpo_s$s --seed $s --report_to wandb
  python -m src.train_grpo --init_adapter outputs/kd_s$s  --out outputs/kd_grpo_s$s  --seed $s --report_to wandb
  # 7. evaluate everything
  for split in test_seen test_heldout_tools; do
    $E --model Qwen/Qwen2.5-0.5B-Instruct --adapter outputs/sft_s$s --name sft_s$s --split $split
    $E --model Qwen/Qwen2.5-0.5B-Instruct --adapter outputs/kd_s$s  --name kd_s$s  --split $split
    $E --model Qwen/Qwen2.5-0.5B-Instruct --adapter outputs/sft_s$s --adapter outputs/sft_grpo_s$s --name sft_grpo_s$s --split $split
    $E --model Qwen/Qwen2.5-0.5B-Instruct --adapter outputs/kd_s$s  --adapter outputs/kd_grpo_s$s  --name kd_grpo_s$s  --split $split
  done
done

python -m src.eval table outputs/eval/*.json | tee outputs/results_table.md
