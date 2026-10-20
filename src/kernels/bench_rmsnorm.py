"""Benchmark Triton RMSNorm vs PyTorch (eager) over hidden sizes and tokens. Writes CSV + PNG to outputs/triton/.
   python -m src.kernels.bench_rmsnorm
   python -m src.kernels.bench_rmsnorm --e2e --model Qwen/Qwen2.5-0.5B-Instruct   # end-to-end tokens/sec
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch
import triton

from .rmsnorm import patch_rmsnorm, rmsnorm, rmsnorm_ref


def bench(dtype=torch.float16):
    rows = []
    for N in [896, 1536, 2048, 4096, 8192]:  # 896 = Qwen2.5-0.5B hidden size
        for M in [128, 1024, 4096, 16384]:  # batch*seq tokens
            x = torch.randn(M, N, device="cuda", dtype=dtype)
            w = torch.randn(N, device="cuda", dtype=dtype)
            t_ref = triton.testing.do_bench(lambda: rmsnorm_ref(x, w))
            t_tri = triton.testing.do_bench(lambda: rmsnorm(x, w))
            gb = 2 * x.numel() * x.element_size() / 1e9  # ideal traffic: read x once + write y once
            rows.append(dict(M=M, N=N, ref_ms=t_ref, triton_ms=t_tri, speedup=t_ref / t_tri,
                             ref_GBps=gb / (t_ref * 1e-3), triton_GBps=gb / (t_tri * 1e-3)))
    return pd.DataFrame(rows)


def e2e(model_name: str, new_tokens: int = 128, reps: int = 3):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).cuda().eval()
    enc = tok("Explain what a tool-calling language model is.", return_tensors="pt").to("cuda")

    def run():
        torch.cuda.synchronize()
        t = time.time()
        with torch.no_grad():
            model.generate(**enc, max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False)
        torch.cuda.synchronize()
        return new_tokens / (time.time() - t)

    run()  # warmup
    base = sum(run() for _ in range(reps)) / reps
    print("patched modules:", patch_rmsnorm(model))
    run()
    patched = sum(run() for _ in range(reps)) / reps
    print(f"tokens/sec  eager={base:.1f}  triton-rmsnorm={patched:.1f}  ratio={patched / base:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2e", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    a = ap.parse_args()
    if a.e2e:
        e2e(a.model)
    else:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        out = Path("outputs/triton")
        out.mkdir(parents=True, exist_ok=True)
        df = bench()
        df.to_csv(out / "rmsnorm_bench.csv", index=False)
        print(df.to_string(index=False))
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for N, g in df.groupby("N"):
            ax[0].plot(g.M, g.speedup, marker="o", label=f"N={N}")
            ax[1].plot(g.M, g.triton_GBps, marker="o", label=f"triton N={N}")
        ax[0].set(xscale="log", xlabel="tokens (M)", ylabel="speedup vs PyTorch", title="RMSNorm speedup")
        ax[1].set(xscale="log", xlabel="tokens (M)", ylabel="GB/s", title="Achieved bandwidth (Triton)")
        ax[0].legend(); ax[1].legend()
        fig.tight_layout(); fig.savefig(out / "rmsnorm_bench.png", dpi=150)
