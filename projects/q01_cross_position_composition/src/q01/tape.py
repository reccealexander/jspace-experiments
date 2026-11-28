"""Switchable nonlinear ops for Qwen3, so that second derivatives can be split by route.

Every source of second-order curvature in a Qwen3 forward pass is one of these
primitive operations. Everything else (linear projections, RoPE, residual adds,
the unembedding) is linear in the activations.

| group     | op                                          | where                          |
|-----------|---------------------------------------------|--------------------------------|
| `norm`    | RMSNorm `w * x / rms(x)`                    | input / post-attention norms   |
| `qknorm`  | per-head RMSNorm on q and k                 | Qwen3 QK-norm                  |
| `score`   | bilinear `s = q k^T * scale`                | attention scores               |
| `softmax` | `p = softmax(s)` (causal)                   | attention pattern              |
| `pv`      | bilinear `o = p v`                          | pattern x value                |
| `mlp`     | `silu(g) * u` (SwiGLU)                      | MLP                            |
| `final`   | final RMSNorm before the unembedding        | readout                        |

The second derivative of a composition of maps is exactly the sum, over primitive
ops, of each op's own second derivative, sandwiched between the forward tangents
at its inputs and the adjoint at its output ("second-order adjoint"):

    d2 z [a, b] = sum_ops  lambda_op^T  D2 op [tau_a, tau_b]

Replacing an op by its tangent plane at the clean point (`linear` mode) keeps all
first derivatives unchanged and sets that op's own term to zero. So the mixed
partial of a model in which only the ops in a set S are nonlinear is exactly
`sum_{op in S}` of their terms. That gives an exact, additive decomposition of the
interaction by route:

- attention route (QK side): `qknorm`, `score`, `softmax`
- attention route (gating of transport): `pv`
- MLP route: `mlp`
- normalization: `norm`, `final`

`Tape` also records the clean values those tangent planes need. It can capture
forward-mode tangents and reverse-mode adjoints at every op, for the closed-form
per-site attribution in `q01.attribution`.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch

GROUPS = ("norm", "qknorm", "score", "softmax", "pv", "mlp", "final")
ROUTES = {
    "attn_qk": ("qknorm", "score", "softmax"),
    "attn_pv": ("pv",),
    "mlp": ("mlp",),
    "norm": ("norm", "final"),
}


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)


def _unpack_tangent(x):
    import torch.autograd.forward_ad as fwAD

    t = fwAD.unpack_dual(x).tangent
    return None if t is None else t.detach().clone()


class Tape:
    """Global switchboard for the patched ops.

    mode:
      - "exact": ordinary forward pass, except for `linear` groups and
        `frozen_pattern` (which use the recorded clean values).
      - "record": exact forward, storing the clean values for every op.
    linear: groups (str) or (group, layer) pairs replaced by their tangent planes.
    frozen_pattern: attention probabilities fixed to the clean ones (the Phase 1a
      "frozen attention" variant; this removes the pattern's first-order pathway too).
    capture: None, "tangent" (store forward-AD tangents of op inputs) or
      "adjoint" (store op outputs with retain_grad, to read their .grad later).
    """

    def __init__(self):
        self.mode = "exact"
        self.linear: frozenset = frozenset()
        self.frozen_pattern = False
        self.clean: dict = {}
        self.capture: str | None = None
        self.captured: dict = {}

    # -- configuration -----------------------------------------------------------------
    def reset(self):
        self.mode, self.linear, self.frozen_pattern = "exact", frozenset(), False
        self.capture, self.captured = None, {}

    def set_nonlinear(self, groups: Iterable[str] | None):
        """Keep only `groups` nonlinear (None = all nonlinear)."""
        if groups is None:
            self.linear = frozenset()
        else:
            groups = set(groups)
            unknown = groups - set(GROUPS)
            if unknown:
                raise ValueError(f"unknown groups {unknown}")
            self.linear = frozenset(g for g in GROUPS if g not in groups)

    def is_linear(self, group: str, layer) -> bool:
        return group in self.linear or (group, layer) in self.linear

    def _rec(self, site, **tensors):
        if self.mode == "record":
            self.clean[site] = {k: v.detach().clone() for k, v in tensors.items()}

    def _cap_in(self, site, **tensors):
        if self.capture == "tangent":
            self.captured.setdefault(site, {}).update({k: _unpack_tangent(v) for k, v in tensors.items()})

    def _cap_out(self, site, **tensors):
        if self.capture == "adjoint":
            for k, v in tensors.items():
                if v.requires_grad:
                    v.retain_grad()
                self.captured.setdefault(site, {})[k] = v
        return tensors

    # -- ops ----------------------------------------------------------------------------
    def rmsnorm(self, site, group, layer, x, weight, eps):
        self._rec(site, x=x)
        self._cap_in(site, x=x)
        if self.mode != "record" and self.is_linear(group, layer):
            x0 = self.clean[site]["x"]
            r0 = torch.rsqrt(x0.pow(2).mean(-1, keepdim=True) + eps)
            d = x - x0
            y = x0 * r0 + d * r0 - x0 * r0.pow(3) * (x0 * d).mean(-1, keepdim=True)
        else:
            y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        self._cap_out(site, y=y)
        return weight * y

    def attention(self, layer, q, k, v, scaling, n_rep):
        """q [B,H,T,dh], k/v [B,Hkv,T,dh] after QK-norm and RoPE. Causal, no padding."""
        site = ("attn", layer)
        k = repeat_kv(k, n_rep)
        v = repeat_kv(v, n_rep)
        T = q.shape[-2]
        causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
        lin = (lambda g: self.mode != "record" and self.is_linear(g, layer))
        c = self.clean.get(site) if self.mode != "record" else None
        if lin("score"):
            s = (c["q"] @ k.transpose(-1, -2) + q @ c["k"].transpose(-1, -2)
                 - c["q"] @ c["k"].transpose(-1, -2)) * scaling
        else:
            s = (q @ k.transpose(-1, -2)) * scaling
        sdt = torch.float64 if s.dtype == torch.float64 else torch.float32
        if self.mode != "record" and self.frozen_pattern:
            p = c["p"].to(s.dtype).expand(s.shape[0], -1, -1, -1)
        elif lin("softmax"):
            p0 = c["p"]
            d = torch.where(causal, s - c["s"], torch.zeros((), dtype=s.dtype, device=s.device))
            p = p0 + p0 * (d - (p0 * d).sum(-1, keepdim=True))
        else:
            p = torch.softmax(s.masked_fill(~causal, float("-inf")).to(sdt), dim=-1).to(s.dtype)
        if lin("pv"):
            o = c["p"] @ v + p @ c["v"] - c["p"] @ c["v"]
        else:
            o = p @ v
        self._rec(site, q=q, k=k, v=v, s=s, p=p)
        self._cap_in(site, q=q, k=k, v=v, s=s, p=p)
        self._cap_out(site, s=s, p=p, o=o)
        return o, p

    def swiglu(self, layer, g, u):
        site = ("mlp", layer)
        self._rec(site, g=g, u=u)
        self._cap_in(site, g=g, u=u)
        if self.mode != "record" and self.is_linear("mlp", layer):
            c = self.clean[site]
            g0, u0 = c["g"], c["u"]
            sg = torch.sigmoid(g0)
            silu0 = g0 * sg
            dsilu0 = sg * (1 + g0 * (1 - sg))
            a = silu0 * u0 + dsilu0 * u0 * (g - g0) + silu0 * (u - u0)
        else:
            # g * sigmoid(g) rather than F.silu: silu's forward-mode formula calls
            # silu_backward, which has no forward-mode derivative (nested jvp fails)
            a = g * torch.sigmoid(g) * u
        self._cap_out(site, a=a)
        return a


TAPE = Tape()
