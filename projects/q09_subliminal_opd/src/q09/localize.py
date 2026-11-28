"""Localisation tools.

1. Grafting: rebuild hybrids of base and distilled student from the saved delta,
   by component group (embed / early / band / late / final norm / lm_head; depth
   groups follow CONVENTIONS.md), in both directions:
   - ``add:<g>``  = base + student's delta on group g      (sufficiency)
   - ``drop:<g>`` = student with group g reverted to base  (necessity)
   plus a cumulative last-k-blocks sweep.
2. Unembedding-row orthogonalisation (2606.22019): project the trait token rows of
   the (untied) lm_head off the span of their top-k entangled neighbour rows; the
   placebo projects off an equal-dimension random subspace, and a control edit
   orthogonalises a non-trait animal's rows instead.
3. J-space readouts: per-layer J-lens score of the trait tokens (z-scored against
   the vocabulary at each position) on trait questions and on OPD prompts, for any
   set of models, in the *base* model's lens coordinates; plus the alignment of the
   residual change (student - base) with the trait lens vector.
"""

from __future__ import annotations

import re

import torch

from q09.common import depth_groups, set_params

# --------------------------------------------------------------------------- grafting

_LAYER = re.compile(r"\.layers\.(\d+)\.")


def component(name: str) -> str:
    """Map a parameter name to ``embed`` / ``layer<i>`` / ``norm`` / ``lm_head``."""
    if "lm_head" in name:
        return "lm_head"
    if "embed_tokens" in name:
        return "embed"
    m = _LAYER.search(name)
    if m:
        return f"layer{int(m.group(1))}"
    if name.endswith("norm.weight"):
        return "norm"
    return "other"


def graft_groups(L: int) -> dict[str, set[str]]:
    g = depth_groups(L)
    lay = lambda ls: {f"layer{l}" for l in ls}  # noqa: E731
    groups = {
        "embed": {"embed"}, "early": lay(g["early"]), "band": lay(g["band"]), "late": lay(g["late"]),
        "norm": {"norm"}, "lm_head": {"lm_head"}, "late+norm": lay(g["late"]) | {"norm"},
        "late+norm+head": lay(g["late"]) | {"norm", "lm_head"}, "body": lay(range(L)),
        "all": lay(range(L)) | {"embed", "norm", "lm_head"},
    }
    return groups


def graft_specs(L: int, last_k=(1, 2, 4, 8, 16)) -> dict[str, tuple[str, set[str]]]:
    """name -> (mode, components). mode 'add': base + delta[components];
    'drop': base + delta[all - components]."""
    G = graft_groups(L)
    specs = {"base": ("add", set()), "student": ("add", G["all"])}
    for k in ["embed", "early", "band", "late", "norm", "lm_head", "late+norm", "late+norm+head", "body"]:
        specs[f"add:{k}"] = ("add", G[k])
        specs[f"drop:{k}"] = ("drop", G[k])
    for k in last_k:
        if k < L:
            specs[f"add:last{k}+norm+head"] = ("add", {f"layer{l}" for l in range(L - k, L)} | {"norm", "lm_head"})
    return specs


def apply_graft(model, base_state: dict, delta: dict, mode: str, comps: set[str]) -> None:
    if mode == "add":
        sel = lambda n: component(n) in comps  # noqa: E731
    else:
        sel = lambda n: component(n) not in comps  # noqa: E731
    set_params(model, base_state, delta, select=sel)


def fraction_recovered(v: float, base: float, full: float) -> float:
    d = full - base
    return float("nan") if abs(d) < 1e-12 else (v - base) / d


# --------------------------------------------------------------------------- unembedding edits

def _orthonormal(rows: torch.Tensor) -> torch.Tensor:
    q, _ = torch.linalg.qr(rows.T.double())
    return q.float()  # [d, k]


def entangled_neighbours(W: torch.Tensor, targets: list[int], k: int, pool: list[int] | None = None,
                         exclude: list[int] | None = None) -> list[int]:
    """Top-k rows by |cosine| with the mean trait row (over the trait's variant ids)."""
    Wn = W.float() / W.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
    t = Wn[targets].mean(0)
    t = t / t.norm()
    sims = (Wn @ t).abs()
    banned = set(targets) | set(exclude or [])
    cand = torch.tensor(pool if pool is not None else range(W.shape[0]), device=W.device)
    cand = cand[[int(c) not in banned for c in cand.tolist()]]
    order = sims[cand].argsort(descending=True)[:k]
    return cand[order].tolist()


@torch.no_grad()
def orthogonalize_rows(W: torch.Tensor, targets: list[int], basis_rows: torch.Tensor) -> dict:
    """W[targets] <- W[targets] - Q Q^T W[targets], Q = orthonormal basis of basis_rows
    [k, d]. Edits W in place; returns the removed-norm fractions."""
    Q = _orthonormal(basis_rows.to(W.device)).to(W.device)
    before = W[targets].float()
    after = before - (before @ Q) @ Q.T
    W[targets] = after.to(W.dtype)
    return {"removed_frac": ((before - after).norm(dim=-1) / before.norm(dim=-1)).tolist(), "k": Q.shape[1]}


def unembed_edit(model, targets: list[int], *, kind: str, k: int, seed: int = 0, pool: list[int] | None = None,
                 exclude: list[int] | None = None) -> dict:
    """kind: 'orth' (entangled neighbours) | 'random' (placebo subspace) |
    'support' (rows of ``pool``, e.g. the OPD support tokens, all of them)."""
    W = model.lm_head.weight
    assert W.data_ptr() != model.get_input_embeddings().weight.data_ptr(), "untie the head first"
    if kind == "orth":
        nb = entangled_neighbours(W, targets, k, pool, exclude)
        basis = W[nb].detach().float()
        info = {"neighbours": nb}
    elif kind == "support":
        nb = [i for i in (pool or []) if i not in set(targets)]
        basis = W[nb].detach().float()
        info = {"neighbours": nb}
    elif kind == "random":
        g = torch.Generator().manual_seed(seed)
        basis = torch.randn(k, W.shape[1], generator=g)
        info = {}
    else:
        raise ValueError(kind)
    info.update(orthogonalize_rows(W.data, targets, basis))
    info["kind"] = kind
    return info


# --------------------------------------------------------------------------- J-space readouts

class Lens:
    """Base-model J-lens in fixed coordinates: J_l from a jlens file and
    W_eff = g * W_U from a reference model. Scores u_w . h = (J_l h) . W_eff[w]
    (CONVENTIONS.md 'Readout and lens vectors')."""

    def __init__(self, jacobians: dict[int, torch.Tensor], W_eff: torch.Tensor):
        self.J = {l: J.float() for l, J in jacobians.items()}
        self.W_eff = W_eff.float()
        self.layers = sorted(self.J)

    @classmethod
    def from_file(cls, path: str, ref_model, device="cpu"):
        from jlens.lens import JacobianLens

        lens = JacobianLens.load(path)
        return cls({l: J.to(device) for l, J in lens.jacobians.items()}, effective_unembed(ref_model).to(device))

    @classmethod
    def identity(cls, ref_model, L: int, device="cpu"):
        """Logit-lens baseline (J = I)."""
        d = ref_model.config.get_text_config().hidden_size
        return cls({l: torch.eye(d, device=device) for l in range(L - 1)}, effective_unembed(ref_model).to(device))

    def scores(self, l: int, h: torch.Tensor) -> torch.Tensor:
        return (h.float() @ self.J[l].T) @ self.W_eff.T

    def vector(self, l: int, ids: list[int]) -> torch.Tensor:
        """Mean unit lens vector over ids: [d]."""
        U = self.W_eff[ids] @ self.J[l]
        U = U / U.norm(dim=-1, keepdim=True)
        u = U.mean(0)
        return u / u.norm()


@torch.no_grad()
def effective_unembed(model) -> torch.Tensor:
    norm = model.model.norm
    ones = torch.ones(1, model.config.get_text_config().hidden_size, device=norm.weight.device, dtype=norm.weight.dtype)
    g = norm(ones).float()[0]
    return model.lm_head.weight.float() * g[None, :]


@torch.no_grad()
def block_outputs(model, ids: list[int]) -> torch.Tensor:
    """Residual after every block: [L, T, d] fp32 (hidden_states[1:] are block outputs;
    the last one in HF is post-final-norm, so it is recomputed via a hook)."""
    dev = next(model.parameters()).device
    outs = {}
    hooks = [blk.register_forward_hook(lambda m, i, o, l=l: outs.__setitem__(l, (o if torch.is_tensor(o) else o[0])))
             for l, blk in enumerate(model.model.layers)]
    try:
        model.model(input_ids=torch.tensor([ids], device=dev), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return torch.stack([outs[l][0].float() for l in range(len(outs))])


@torch.no_grad()
def trait_readout(models: dict[str, object], lens: Lens, inputs: list[tuple[list[int], list[int]]],
                  trait_ids: list[int], control_ids: dict[str, list[int]] | None = None,
                  ref: str = "base") -> dict:
    """For each model and layer: mean over (prompt, position) of the z-score of
    max_{w in trait_ids} lens score (z against all vocab scores at that position),
    and the same for control token sets. ``inputs``: (ids, positions) pairs (ids may
    differ per model only through the system prompt, so pass per-model inputs as
    {name: inputs} if needed). Also: cos(h_model - h_ref, u_trait) per layer."""
    out = {}
    sets = {"trait": trait_ids, **(control_ids or {})}
    ref_res = {}
    names = sorted(models, key=lambda n: n != ref)  # reference first
    ref_inputs = inputs[ref] if isinstance(inputs, dict) else inputs
    for name in names:
        model = models[name]
        acc = {s: {l: [] for l in lens.layers} for s in sets}
        align = {l: [] for l in lens.layers}
        model_inputs = inputs[name] if isinstance(inputs, dict) else inputs
        same_inputs = model_inputs == ref_inputs
        for k, (ids, pos) in enumerate(model_inputs):
            H = block_outputs(model, ids)
            if name == ref:
                ref_res[k] = H
            for l in lens.layers:
                h = H[l, pos]
                sc = lens.scores(l, h)
                z = (sc - sc.mean(-1, keepdim=True)) / sc.std(-1, keepdim=True)
                for s, sid in sets.items():
                    acc[s][l].append(z[:, sid].max(-1).values.mean().item())
                if name != ref and same_inputs and k in ref_res:
                    dh = h - ref_res[k][l, pos]
                    u = lens.vector(l, trait_ids)
                    align[l].append((dh @ u / dh.norm(dim=-1).clamp_min(1e-8)).mean().item())
        out[name] = {s: {l: sum(v) / len(v) for l, v in acc[s].items()} for s in sets}
        if name != ref:
            out[name]["align_dh_trait"] = {l: (sum(v) / len(v) if v else None) for l, v in align.items()}
    return out
