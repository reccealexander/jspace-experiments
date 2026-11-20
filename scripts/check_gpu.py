"""Sanity-check the CUDA setup: device, arch support, bf16 matmul, and the
forward-over-reverse HVP path that the second-order experiments rely on."""

import torch
from torch.func import grad, jvp

print("torch", torch.__version__, "| cuda", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA not available"
cap = torch.cuda.get_device_capability(0)
print("device:", torch.cuda.get_device_name(0), "| capability:", cap)
print("arch list:", torch.cuda.get_arch_list())

x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
print("bf16 matmul ok:", (x @ x).float().norm().item() > 0)

# HVP check against the analytic Hessian of f(v) = sum(sin(v)^2): diag(2 cos 2v)


def f(v):
    return (v.sin() ** 2).sum()


v = torch.randn(8, device="cuda", dtype=torch.float64)
u = torch.randn_like(v)
_, hvp = jvp(grad(f), (v,), (u,))
expected = 2 * torch.cos(2 * v) * u
print("HVP max abs err vs analytic:", (hvp - expected).abs().max().item())

free, total = torch.cuda.mem_get_info()
print(f"GPU-visible memory: {free / 1e9:.1f} GB free / {total / 1e9:.1f} GB total")
