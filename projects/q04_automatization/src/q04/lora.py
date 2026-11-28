"""Minimal, dependency-free LoRA for HF decoder models.

Self-contained on purpose (no peft): the adapter is a thin wrapper around each
targeted ``nn.Linear``; adapters are saved as a small state dict and can be
hot-swapped into an already-wrapped model (no reload between checkpoints) or
merged into the base weights.

    lora = inject_lora(model, r=16, alpha=32, targets=DEFAULT_TARGETS, seed=0)
    ...train lora_parameters(model)...
    save_adapter(path, model, meta={...});  load_adapter(path, model)
    zero_adapter(model)    # back to the base model, still wrapped
    merge_lora(model)      # fold into weights and unwrap

LoRA parameters are kept in fp32 (the base stays in its own dtype); the update is
``y = base(x) + (dropout(x) @ A^T @ B^T) * alpha / r`` with ``B`` initialized to
zero so step 0 is exactly the base model.
"""

from __future__ import annotations

import math
import os

import torch
from torch import nn

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0,
                 generator: torch.Generator | None = None):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        with torch.no_grad():
            # kaiming-uniform(a=sqrt(5)) as in nn.Linear / peft, from a seeded CPU generator
            bound = 1.0 / math.sqrt(base.in_features)
            A = torch.rand(r, base.in_features, generator=generator) * 2 * bound - bound
            self.lora_A.copy_(A.to(dev))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.enabled = True

    @property
    def weight(self):  # some HF code paths read .weight (dtype/device probes)
        return self.base.weight

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        z = self.dropout(x).to(self.lora_A.dtype) @ self.lora_A.T @ self.lora_B.T
        return y + (z * self.scale).to(y.dtype)

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scale


def _named_targets(model: nn.Module, targets):
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            if isinstance(child, nn.Linear) and child_name in targets:
                yield module, child_name, f"{name}.{child_name}" if name else child_name


def inject_lora(model: nn.Module, *, r: int = 16, alpha: float = 32.0, dropout: float = 0.0,
                targets=DEFAULT_TARGETS, seed: int = 0) -> dict[str, LoRALinear]:
    """Wrap every ``nn.Linear`` whose attribute name is in ``targets``. Freezes all
    base parameters. Returns {qualified_name: LoRALinear}."""
    for p in model.parameters():
        p.requires_grad_(False)
    gen = torch.Generator().manual_seed(seed)
    wrapped = {}
    for parent, child_name, qual in list(_named_targets(model, targets)):
        lin = getattr(parent, child_name)
        mod = LoRALinear(lin, r, alpha, dropout, generator=gen)
        setattr(parent, child_name, mod)
        wrapped[qual] = mod
    if not wrapped:
        raise ValueError(f"no nn.Linear named {targets} found")
    return wrapped


def lora_modules(model: nn.Module) -> dict[str, LoRALinear]:
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    out = []
    for m in lora_modules(model).values():
        out += [m.lora_A, m.lora_B]
    return out


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    sd = {}
    for n, m in lora_modules(model).items():
        sd[f"{n}.lora_A"] = m.lora_A.detach().cpu().clone()
        sd[f"{n}.lora_B"] = m.lora_B.detach().cpu().clone()
    return sd


def load_lora_state_dict(model: nn.Module, sd: dict[str, torch.Tensor]) -> None:
    mods = lora_modules(model)
    expected = {f"{n}.lora_{x}" for n in mods for x in "AB"}
    if set(sd) != expected:
        missing, extra = expected - set(sd), set(sd) - expected
        raise KeyError(f"adapter mismatch: {len(missing)} missing, {len(extra)} unexpected")
    with torch.no_grad():
        for n, m in mods.items():
            m.lora_A.copy_(sd[f"{n}.lora_A"].to(m.lora_A.device, m.lora_A.dtype))
            m.lora_B.copy_(sd[f"{n}.lora_B"].to(m.lora_B.device, m.lora_B.dtype))


def zero_adapter(model: nn.Module) -> None:
    with torch.no_grad():
        for m in lora_modules(model).values():
            m.lora_B.zero_()


def set_enabled(model: nn.Module, enabled: bool) -> None:
    for m in lora_modules(model).values():
        m.enabled = enabled


def merge_lora(model: nn.Module) -> None:
    """Fold each adapter into its base weight (computed in fp32) and unwrap."""
    for parent, child_name, _ in list(_wrapped_children(model)):
        mod = getattr(parent, child_name)
        with torch.no_grad():
            W = mod.base.weight
            W.copy_((W.float() + mod.delta_weight().to(W.device)).to(W.dtype))
        setattr(parent, child_name, mod.base)


def _wrapped_children(model):
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            if isinstance(child, LoRALinear):
                yield module, child_name, name


def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_adapter(path: str, model: nn.Module, meta: dict | None = None) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    _atomic_save({"lora": lora_state_dict(model), "meta": meta or {}}, path)


def load_adapter(path: str, model: nn.Module) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    load_lora_state_dict(model, ck["lora"])
    return ck.get("meta", {})


@torch.no_grad()
def delta_norm(model: nn.Module) -> float:
    """Total Frobenius norm of all weight updates, sqrt(sum ||scale * B A||_F^2), via
    ||BA||_F^2 = tr((B^T B)(A A^T)) on r x r matrices (cheap)."""
    tot = 0.0
    for m in lora_modules(model).values():
        tot += (m.scale ** 2) * torch.trace((m.lora_B.T @ m.lora_B) @ (m.lora_A @ m.lora_A.T)).item()
    return max(tot, 0.0) ** 0.5


def n_lora_params(model: nn.Module) -> int:
    return sum(p.numel() for p in lora_parameters(model))
