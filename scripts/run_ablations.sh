#!/usr/bin/env bash
# LoRA + KD ablations (single seed each; use SEEDS for the main config only). Evaluate each with src.eval afterwards.
set -euo pipefail
for r in 4 8 16 32; do python -m src.train_sft --out outputs/abl_rank$r --r $r --seed 0; done
python -m src.train_sft --out outputs/abl_attnonly --targets attn --seed 0
for f in 0.25 0.5 1.0; do python -m src.train_sft --out outputs/abl_frac$f --frac $f --seed 0; done
for T in 1 2 4; do python -m src.train_kd --out outputs/abl_kd_T$T --T $T --kd_alpha 0.5 --seed 0; done
for a in 0 0.3 0.5 0.7 1.0; do python -m src.train_kd --out outputs/abl_kd_a$a --kd_alpha $a --T 2 --seed 0; done
# GRPO beta ablation and RLAIF variant
for b in 0 0.02 0.04; do python -m src.train_grpo --init_adapter outputs/sft_s0 --beta $b --out outputs/abl_grpo_beta$b --seed 0; done
python -m src.train_grpo --init_adapter outputs/sft_s0 --judge --out outputs/rlaif_s0 --seed 0
