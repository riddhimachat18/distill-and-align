"""Fused RMSNorm in Triton (one program per row: load once, reduce, scale, store once).
RMSNorm is memory-bound, so the win comes from fewer HBM round-trips, not fewer FLOPs.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def rmsnorm_kernel(x_ptr, w_ptr, y_ptr, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = x * rstd * w
    tl.store(y_ptr + row * stride + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    y = torch.empty_like(x2)
    M, N = x2.shape
    block = triton.next_power_of_2(N)
    num_warps = min(max(block // 256, 1), 8)
    rmsnorm_kernel[(M,)](x2, w, y, x2.stride(0), N, eps, BLOCK=block, num_warps=num_warps)
    return y.reshape(x.shape)


def rmsnorm_ref(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Matches HF Qwen2RMSNorm: fp32 statistics, cast back to input dtype *before* multiplying by the weight."""
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(-1, keepdim=True)
    return w * (xf * torch.rsqrt(var + eps)).to(x.dtype)


def patch_rmsnorm(model) -> int:
    """Monkeypatch every *RMSNorm module's forward to use the Triton kernel. Returns number patched."""
    n = 0
    for m in model.modules():
        if type(m).__name__.endswith("RMSNorm"):
            def fwd(hidden_states, _m=m):
                return rmsnorm(hidden_states, _m.weight, getattr(_m, "variance_epsilon", 1e-6))
            m.forward = fwd
            n += 1
    return n
