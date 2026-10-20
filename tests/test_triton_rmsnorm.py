"""GPU test (skipped without CUDA):  pytest tests/test_triton_rmsnorm.py -v"""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

TOL = {torch.float32: (1e-5, 1e-5), torch.float16: (1e-2, 1e-2), torch.bfloat16: (5e-2, 5e-2)}


@pytest.mark.parametrize("shape", [(1, 896), (4, 128, 896), (2, 17, 2048), (8, 256, 4096), (3, 1000)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_matches_reference(shape, dtype):
    from src.kernels.rmsnorm import rmsnorm, rmsnorm_ref

    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("bf16 unsupported")
    torch.manual_seed(0)
    x = torch.randn(*shape, device="cuda", dtype=dtype)
    w = torch.randn(shape[-1], device="cuda", dtype=dtype)
    rtol, atol = TOL[dtype]
    torch.testing.assert_close(rmsnorm(x, w), rmsnorm_ref(x, w), rtol=rtol, atol=atol)
