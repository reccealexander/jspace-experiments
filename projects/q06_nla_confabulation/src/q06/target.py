"""Target-model side: residuals at chosen positions and lens readouts.

Readout definitions (CONVENTIONS.md):
  J-lens  at layer l:  lm_head(final_norm(J_l h))   (= JacobianLens.apply)
  logit lens at l:     lm_head(final_norm(h))
  output:              lm_head(final_norm(h_{L-1}))  (the model's own next-token distribution)
Scores are full-vocabulary log-softmax values; ranks are 1-based over the vocabulary.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from q06.models import decoder, input_device, lm_head


@torch.no_grad()
def capture_residuals(model, ids_list: Sequence[Sequence[int]], positions_list: Sequence[Sequence[int]],
                      layers: Sequence[int], *, batch_size: int = 8, dtype=torch.float16) -> list[torch.Tensor]:
    """Block outputs at ``layers`` for each sequence's ``positions``:
    one tensor [n_pos, n_layers, d] per sequence (CPU, ``dtype``). Right padding, so
    absolute positions are unchanged (causal attention: padding after p is invisible)."""
    layers = list(layers)
    dec = decoder(model)
    dev = input_device(model)
    pad = 0
    out: list[torch.Tensor] = []
    for i in range(0, len(ids_list), batch_size):
        chunk = ids_list[i:i + batch_size]
        T = max(len(s) for s in chunk)
        ids = torch.full((len(chunk), T), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, s in enumerate(chunk):
            ids[j, :len(s)] = torch.tensor(list(s))
            mask[j, :len(s)] = 1
        saved: dict[int, torch.Tensor] = {}
        hooks = []
        for l in layers:
            def hook(mod, inp, output, l=l):
                saved[l] = (output if torch.is_tensor(output) else output[0]).detach()
            hooks.append(dec.layers[l].register_forward_hook(hook))
        try:
            dec(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        for j, pos in enumerate(positions_list[i:i + batch_size]):
            p = torch.tensor(list(pos), device=dev)
            out.append(torch.stack([saved[l][j, p] for l in layers], 1).to(dtype).cpu())
    return out


class Readouts:
    """Computes readout log-probs from stored residuals (GPU or CPU)."""

    def __init__(self, W_U: torch.Tensor, norm_weight: torch.Tensor, eps: float,
                 jacobians: dict[int, torch.Tensor] | None, *, device="cpu"):
        self.device = device
        self.W_U = W_U.float().to(device)
        self.g = norm_weight.float().to(device)
        self.eps = eps
        self.J = {l: J.float().to(device) for l, J in (jacobians or {}).items()}

    @classmethod
    def from_model(cls, model, lens=None, layers=None, *, device=None):
        dec = decoder(model)
        norm = dec.norm
        eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
        jac = None
        if lens is not None:
            keep = lens.source_layers if layers is None else [l for l in layers if l in lens.jacobians]
            jac = {l: lens.jacobians[l] for l in keep}
        W = lm_head(model).weight
        return cls(W, norm.weight, eps, jac, device=device or W.device)

    def _norm(self, x):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.g

    def logits(self, h: torch.Tensor, layer: int | None, kind: str) -> torch.Tensor:
        """h [n, d] residuals at ``layer``; kind in {'jlens','logit','output'}."""
        x = h.float().to(self.device)
        if kind == "jlens":
            x = x @ self.J[layer].T
        elif kind not in ("logit", "output"):
            raise ValueError(kind)
        return self._norm(x) @ self.W_U.T

    def candidate_scores(self, h: torch.Tensor, layer: int | None, kind: str,
                         variants: Sequence[Sequence[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """For one residual h [d] and C candidates (each a list of token-id variants):
        (best log-prob [C], best rank [C]) where best = the highest-scoring variant.
        Candidates with no variants get (-inf, vocab+1)."""
        z = self.logits(h[None], layer, kind)[0]
        lp = torch.log_softmax(z, -1)
        V = z.shape[0]
        sc = torch.full((len(variants),), float("-inf"))
        rk = torch.full((len(variants),), V + 1, dtype=torch.long)
        for c, ids in enumerate(variants):
            ids = [i for i in ids if 0 <= i < V]
            if not ids:
                continue
            t = torch.tensor(ids, device=z.device)
            best = z[t].max()
            sc[c] = lp[t].max().item()
            rk[c] = int((z > best).sum().item()) + 1
        return sc, rk


def score_variants(tok, entity: str, gloss_index: dict[str, list[int]] | None = None) -> list[int]:
    """Token ids that count as 'the readout contains this entity': the first token of
    every surface variant (CONVENTIONS: jspace.first_token_ids), plus glossed
    non-English single tokens whose English gloss equals the entity."""
    ids = set()
    for form in {entity, entity.lower(), entity.capitalize()}:
        for text in (" " + form, form):
            enc = tok.encode(text, add_special_tokens=False)
            if enc:
                ids.add(enc[0])
    if gloss_index:
        ids.update(gloss_index.get(entity.strip().lower(), []))
    return sorted(ids)


def build_gloss_index(gloss: dict[str, str], tok) -> dict[str, list[int]]:
    """English gloss -> non-ASCII token ids (Qwen lenses often read out CJK tokens)."""
    idx: dict[str, list[int]] = {}
    for k, v in gloss.items():
        try:
            tid = int(k)
        except ValueError:
            continue
        if not isinstance(v, str) or not v.strip() or v.strip() == "?":
            continue
        s = tok.decode([tid])
        if s.isascii():
            continue
        idx.setdefault(v.strip().lower(), []).append(tid)
    return idx
