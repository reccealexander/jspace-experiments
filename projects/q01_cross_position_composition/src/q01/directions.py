"""Unit directions for the interaction probes (conventions from CONVENTIONS.md).

- J-lens vector for token w at layer l: u = J_l^T (g * W_U[w]), unit-normalized, where
  g = final_norm(1) is the RMSNorm gain. Same as `jspace.LensVectors.vectors` but
  without materializing the [vocab, d] dictionary (keeps 0.6B CPU runs under 4 GB).
- Logit-lens vector: g * W_U[w], unit-normalized.
- Sigma-matched random: a sample from N(0, Sigma_l), Sigma_l the residual covariance
  at layer l estimated from WikiText positions past the attention sinks, with the
  `drop_massive` largest-magnitude (massive-activation) dimensions zeroed first.
- Isotropic random.
"""

from __future__ import annotations

import json

import torch


def norm_gain(model) -> torch.Tensor:
    n = model.decoder.norm
    return (n.weight.float() * torch.rsqrt(torch.tensor(1.0 + n.variance_epsilon))).to(model.device)


class Directions:
    def __init__(self, model, lens):
        self.model = model
        self.lens = lens
        self.g = norm_gain(model)
        self._J: dict[int, torch.Tensor] = {}

    def J(self, layer):
        if layer not in self._J:
            if len(self._J) >= 4:
                self._J.pop(next(iter(self._J)))
            self._J[layer] = self.lens.jacobians[layer].to(self.model.device, torch.float32)
        return self._J[layer]

    def w_eff(self, ids):
        W = self.model.hf.lm_head.weight
        return W[torch.as_tensor(ids, device=W.device)].float() * self.g[None]

    def jlens(self, layer, ids):
        U = self.w_eff(ids) @ self.J(layer)
        return (U / U.norm(dim=-1, keepdim=True)).to(self.model.dtype)

    def logit(self, ids):
        U = self.w_eff(ids)
        return (U / U.norm(dim=-1, keepdim=True)).to(self.model.dtype)

    def lens_scores(self, layer, h):
        """Lens scores u_w . h for h [..., d] over the full vocabulary (same ranking as
        the lens readout). Chunked over the vocabulary."""
        hJ = h.float() @ self.J(layer).T  # [..., d]
        W = self.model.hf.lm_head.weight
        out = []
        for i in range(0, W.shape[0], 32768):
            out.append(hJ @ (W[i:i + 32768].float() * self.g[None]).T)
        return torch.cat(out, -1)

    def isotropic(self, gen, n=1):
        v = torch.randn(n, self.model.d_model, generator=gen, device=gen.device).to(self.model.device)
        return (v / v.norm(dim=-1, keepdim=True)).to(self.model.dtype)


class SigmaSampler:
    """Random directions with the residual covariance of a layer."""

    def __init__(self, samples: torch.Tensor, drop_massive: int = 3):
        X = samples.float()
        self.mu = X.mean(0)
        Xc = X - self.mu
        self.massive = X.abs().mean(0).topk(drop_massive).indices if drop_massive else torch.tensor([], dtype=torch.long)
        Xc[:, self.massive] = 0
        self.Xc = Xc / (len(X) - 1) ** 0.5

    def sample(self, gen, n=1):
        w = torch.randn(n, self.Xc.shape[0], generator=gen, device=gen.device).to(self.Xc.device)
        v = w @ self.Xc
        return v / v.norm(dim=-1, keepdim=True)


@torch.no_grad()
def residual_samples(model, texts, layers, *, max_tokens=128, skip_first=16, max_per_text=64):
    """Clean residuals {layer: [N, d]} at positions skip_first .. T-2 (CONVENTIONS)."""
    out = {l: [] for l in layers}
    for text in texts:
        ids = model.tok(text, return_tensors="pt", truncation=True, max_length=max_tokens).input_ids.to(model.device)
        _, rec = model.run(ids, record_layers=tuple(layers), batch=1)
        T = ids.shape[1]
        if T - 1 <= skip_first:
            continue
        idx = torch.arange(skip_first, T - 1)[:max_per_text]
        for l in layers:
            out[l].append(rec[l][0, idx].float().cpu())
    return {l: torch.cat(v) for l, v in out.items()}


def load_texts(path, n):
    with open(path) as f:
        data = json.load(f)
    return [t for t in data if isinstance(t, str)][:n]
