"""A small, self-contained LoRA implementation (no peft dependency).

    lora = inject_lora(model, LoRAConfig(r=16, alpha=32, targets=("q_proj", ...)))
    ...train lora.parameters()...
    save_lora(model, "adapter.safetensors", cfg)      # only A/B weights + config
    load_lora(model, "adapter.safetensors")           # injects if needed, loads weights
    merge_lora(model)                                  # folds B@A into the base weights

The wrapped layer computes ``base(x) + scale * B(A(dropout(x)))`` with ``A`` and
``B`` kept in fp32 (the base stays in its own dtype). ``B`` is zero-initialized,
so a freshly injected model is exactly the base model.

Reusable by other projects: nothing here is specific to Q12.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import torch
from safetensors.torch import load_file, save_file
from torch import nn

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass
class LoRAConfig:
    r: int = 16
    alpha: float = 32.0
    dropout: float = 0.05
    targets: tuple[str, ...] = DEFAULT_TARGETS
    layers: list[int] | None = None  # restrict to these decoder layers (None = all)
    init_seed: int = 0

    @property
    def scale(self) -> float:
        return self.alpha / self.r

    def to_json(self) -> str:
        d = asdict(self)
        d["targets"] = list(self.targets)
        return json.dumps(d)

    @classmethod
    def from_json(cls, s: str) -> "LoRAConfig":
        d = json.loads(s)
        d["targets"] = tuple(d["targets"])
        return cls(**d)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, scale: float, dropout: float, generator: torch.Generator):
        super().__init__()
        self.base = base
        self.r, self.scale = r, scale
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        dev = base.weight.device
        A = torch.empty(r, base.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(A, a=math.sqrt(5), generator=generator)
        self.lora_A = nn.Parameter(A.to(dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))
        self.merged = False
        self.enabled = True

    @property
    def weight(self):  # some HF code paths read .weight
        return self.base.weight

    def forward(self, x):
        out = self.base(x)
        if self.merged or not self.enabled:
            return out
        z = self.dropout(x).to(torch.float32) @ self.lora_A.T @ self.lora_B.T
        return out + (self.scale * z).to(out.dtype)

    def delta_weight(self) -> torch.Tensor:
        return self.scale * (self.lora_B @ self.lora_A)


def _decoder_layers(model):
    for path in ("model.layers", "model.model.layers", "transformer.h"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise ValueError("could not find decoder layers")


def inject_lora(model: nn.Module, cfg: LoRAConfig) -> list[nn.Parameter]:
    """Wrap target linears in place. Freezes every base parameter. Returns the
    LoRA parameters (in a deterministic order)."""
    for p in model.parameters():
        p.requires_grad_(False)
    gen = torch.Generator().manual_seed(cfg.init_seed)
    layers = _decoder_layers(model)
    which = range(len(layers)) if cfg.layers is None else cfg.layers
    params = []
    for li in which:
        layer = layers[li]
        for name, module in list(layer.named_modules()):
            for child_name, child in list(module.named_children()):
                if child_name in cfg.targets and isinstance(child, nn.Linear):
                    wrapped = LoRALinear(child, cfg.r, cfg.scale, cfg.dropout, gen)
                    setattr(module, child_name, wrapped)
                    params += [wrapped.lora_A, wrapped.lora_B]
    if not params:
        raise ValueError(f"no target modules {cfg.targets} found")
    model._q12_lora_cfg = cfg
    return params


def lora_modules(model: nn.Module) -> dict[str, LoRALinear]:
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    ps = []
    for m in lora_modules(model).values():
        ps += [m.lora_A, m.lora_B]
    return ps


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    sd = {}
    for n, m in lora_modules(model).items():
        sd[f"{n}.lora_A"] = m.lora_A.detach().cpu().contiguous()
        sd[f"{n}.lora_B"] = m.lora_B.detach().cpu().contiguous()
    return sd


def save_lora(model: nn.Module, path: str, cfg: LoRAConfig | None = None) -> None:
    cfg = cfg or model._q12_lora_cfg
    save_file(lora_state_dict(model), path, metadata={"lora_config": cfg.to_json()})


def read_lora_config(path: str) -> LoRAConfig:
    from safetensors import safe_open
    with safe_open(path, framework="pt") as f:
        return LoRAConfig.from_json(f.metadata()["lora_config"])


def load_lora(model: nn.Module, path: str) -> LoRAConfig:
    """Inject (if not already injected) and load adapter weights from ``path``."""
    cfg = read_lora_config(path)
    if not lora_modules(model):
        inject_lora(model, cfg)
    sd = load_file(path)
    mods = lora_modules(model)
    missing = set(f"{n}.lora_{x}" for n in mods for x in "AB") - set(sd)
    if missing:
        raise KeyError(f"adapter is missing {len(missing)} tensors, e.g. {sorted(missing)[:3]}")
    with torch.no_grad():
        for n, m in mods.items():
            m.lora_A.copy_(sd[f"{n}.lora_A"].to(m.lora_A.device))
            m.lora_B.copy_(sd[f"{n}.lora_B"].to(m.lora_B.device))
    return cfg


@torch.no_grad()
def merge_lora(model: nn.Module) -> None:
    """Fold every adapter into its base weight (in the base dtype); the LoRA path
    is then skipped. Irreversible up to rounding."""
    for m in lora_modules(model).values():
        if not m.merged:
            m.base.weight += m.delta_weight().to(m.base.weight.dtype)
            m.merged = True


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    """Toggle the LoRA path without merging (base-vs-adapter comparisons on one copy)."""
    for m in lora_modules(model).values():
        if m.merged and not enabled:
            raise RuntimeError("cannot disable a merged adapter")
        m.enabled = enabled
