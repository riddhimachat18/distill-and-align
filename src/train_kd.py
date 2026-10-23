"""Knowledge distillation: LoRA student trained with alpha*CE + (1-alpha)*T^2*KL(teacher||student).

Example:  python -m src.train_kd --out outputs/kd_T2_a0.5_s0 --T 2 --kd_alpha 0.5 --seed 0
kd_alpha=1.0 is plain SFT (control). Uses the same LoRA config / data / hyper-parameters as train_sft.
"""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, Trainer

from .hf_utils import DTYPES, TEACHER, Collator
from .train_sft import add_common_args, finish, prepare


def kd_loss(s_logits, t_logits, labels, T: float = 2.0, alpha: float = 0.5):
    """alpha * CE(student, hard labels) + (1 - alpha) * T^2 * KL(teacher_T || student_T), on assistant tokens only."""
    s = s_logits[:, :-1, :]  # shift for next-token prediction
    t = t_logits[:, :-1, :]
    y = labels[:, 1:]
    mask = y != -100
    V = min(s.size(-1), t.size(-1))  # padded vocab sizes can differ between Qwen sizes; use the shared range
    s, t = s[..., :V][mask].float(), t[..., :V][mask].float()
    ce = F.cross_entropy(s, y[mask])
    if alpha >= 1.0:
        return ce
    kl = F.kl_div(F.log_softmax(s / T, dim=-1), F.softmax(t / T, dim=-1), reduction="batchmean") * (T * T)
    return alpha * ce + (1 - alpha) * kl


class KDTrainer(Trainer):
    def __init__(self, *a, teacher=None, T=2.0, kd_alpha=0.5, **kw):
        super().__init__(*a, **kw)
        self.model_accepts_loss_kwargs = False  # let Trainer divide the loss by grad-accum steps (else logged loss is x accum)
        self.teacher, self.T, self.kd_alpha = teacher, T, kd_alpha
        if self.teacher is not None:
            self.teacher.to(self.args.device).eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        labels = inputs.pop("labels")
        out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        if self.teacher is None:  # kd_alpha == 1 -> plain CE, no teacher needed
            t_logits = out.logits
        else:
            with torch.no_grad():
                t_logits = self.teacher(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits
        loss = kd_loss(out.logits, t_logits, labels, self.T, self.kd_alpha)
        return (loss, out) if return_outputs else loss


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--teacher", default=TEACHER)
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--kd_alpha", type=float, default=0.5)
    args = ap.parse_args()
    model, tok, train_ds, val_ds, targs = prepare(args)
    teacher = None
    if args.kd_alpha < 1.0:
        teacher = AutoModelForCausalLM.from_pretrained(args.teacher, torch_dtype=DTYPES["bf16" if args.precision == "bf16" else "fp16"])
        print("vocab sizes (student, teacher):", model.config.vocab_size, teacher.config.vocab_size)
    trainer = KDTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                        data_collator=Collator(tok.pad_token_id), teacher=teacher, T=args.T, kd_alpha=args.kd_alpha)
    finish(trainer, model, tok, args, {"method": "kd", "T": args.T, "kd_alpha": args.kd_alpha})


if __name__ == "__main__":
    main()
