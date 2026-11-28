"""Layer grafting: build "base with some components taken from a donor" and measure
how much of the donor's behaviour that component set carries.

A model has these components: ``embed`` (input embedding), ``layers.{i}``
(decoder block ``i``, including its two RMSNorms), ``norm`` (final norm) and
``unembed`` (LM head). Qwen3-0.6B/1.7B/4B tie the embedding and the LM head. The
work model is untied, so that ``embed`` and ``unembed`` can come from different
sources. When both come from the same model, the result equals the tied model.

``Grafter`` keeps one work model and copies tensors into it in place, so a profile
of dozens of grafts costs dozens of forward passes and no extra model copies.

Grafting the first ``k`` blocks plus ``embed`` from the donor is the same as
running the base model's remaining blocks on the donor's residual after block
``k-1``. A prefix-graft profile is therefore also an activation-swap profile.
"""

from __future__ import annotations

import copy
import re

import torch

from q08 import losses as L
from q08.rollout import Packed, causal_lm, response_logits

_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def component_of(name: str) -> str:
    m = _LAYER.search(name)
    if m:
        return f"layers.{m.group(1)}"
    if "embed_tokens" in name:
        return "embed"
    if name.startswith("lm_head"):
        return "unembed"
    if name.endswith("norm.weight") or ".norm." in name:
        return "norm"
    raise ValueError(f"cannot assign {name!r} to a component")


def untied_copy(model):
    """A deep copy of ``model`` whose LM head has its own weight tensor."""
    work = copy.deepcopy(causal_lm(model))
    lm_w = work.lm_head.weight
    if lm_w.data_ptr() == work.model.embed_tokens.weight.data_ptr():
        work.lm_head.weight = torch.nn.Parameter(lm_w.detach().clone(), requires_grad=False)
        work.config.tie_word_embeddings = False
        if hasattr(work.config, "get_text_config"):
            work.config.get_text_config().tie_word_embeddings = False
    work.requires_grad_(False)
    return work.eval()


def all_components(n_layers: int) -> list[str]:
    return ["embed", *[f"layers.{i}" for i in range(n_layers)], "norm", "unembed"]


def standard_specs(n_layers: int) -> dict[str, set[str]]:
    """Named donor-component sets. ``suffix_k`` = the last k blocks plus the final
    norm and head; ``suffixblocks_k`` = the last k blocks only; ``prefix_k`` = embed
    plus the first k blocks; ``only_i`` / ``revert_i`` = block i alone from the
    donor, or everything from the donor except block i."""
    Lr = n_layers
    blocks = [f"layers.{i}" for i in range(Lr)]
    full = set(all_components(Lr))
    specs = {"base": set(), "donor": full, "head": {"norm", "unembed"}, "unembed": {"unembed"},
             "embed": {"embed"}, "embed+head": {"embed", "norm", "unembed"}}
    for k in range(1, Lr + 1):
        specs[f"suffix_{k}"] = set(blocks[Lr - k:]) | {"norm", "unembed"}
        specs[f"suffixblocks_{k}"] = set(blocks[Lr - k:])
        specs[f"prefix_{k}"] = {"embed", *blocks[:k]}
    for i in range(Lr):
        specs[f"only_{i}"] = {blocks[i]}
        specs[f"revert_{i}"] = full - {blocks[i]}
    return specs


class Grafter:
    def __init__(self, base, donor):
        self.base, self.donor = causal_lm(base), causal_lm(donor)
        self.work = untied_copy(self.base)
        self.n_layers = self.work.config.num_hidden_layers
        self._names = [n for n, _ in self.work.named_parameters()]
        for n in self._names:
            component_of(n)  # fail early on unknown parameter names
        bshapes = {n: self.base.get_parameter(n).shape for n in self._names}
        for n in self._names:
            if self.donor.get_parameter(n).shape != bshapes[n]:
                raise ValueError(f"base and donor differ in shape at {n}")
        self.current: set[str] | None = None

    @torch.no_grad()
    def set(self, donor_components: set[str]):
        bad = set(donor_components) - set(all_components(self.n_layers))
        if bad:
            raise ValueError(f"unknown components {sorted(bad)}")
        for n in self._names:
            src = self.donor if component_of(n) in donor_components else self.base
            self.work.get_parameter(n).copy_(src.get_parameter(n))
        self.current = set(donor_components)
        return self.work


@torch.no_grad()
def graft_profile(grafter: Grafter, packs: list[Packed], specs: dict[str, set[str]], *, teacher_logits=None,
                  device="cuda", n_boot: int = 1000, seed: int = 0) -> dict:
    """For every spec, on ``packs``:

    * ``kl_donor``: mean per-token ``KL(donor || graft)``.
    * ``recovery``: ``1 - KL(donor||graft) / KL(donor||base)``.
    * ``recovery_lo`` / ``recovery_hi``: 95% bootstrap CI over sequences (paired with
      the base spec, so it is a ratio of resampled token sums).

    If ``teacher_logits`` (one ``[B, T, V]`` tensor per pack, in student vocab) is
    given, also ``kl_teacher`` = ``KL(teacher || graft)`` and the teacher-gain
    recovery ``(T_base - T_graft) / (T_base - T_donor)``."""
    donor_lp = []
    for p in packs:
        # fp32: bf16 log-probs (|log p| ~ 10) carry ~0.03 absolute error, enough to bias KL(donor||graft)
        donor_lp.append(torch.log_softmax(response_logits(grafter.donor, p.to(device)).float(), -1))
    ntok_seq = torch.cat([p.mask.sum(1).double() for p in packs])
    seq_kd, out = {}, {}
    for name, comps in specs.items():
        model = grafter.set(comps)
        kd, kt = [], 0.0
        for j, p in enumerate(packs):
            p = p.to(device)
            lg = response_logits(model, p).float()
            m = p.mask
            kd.append((L.kl_per_token(lg, donor_lp[j], "forward") * m).sum(1).double().cpu())  # KL(donor||graft)
            if teacher_logits is not None:
                kt += L.masked_sum(L.kl_per_token(lg, teacher_logits[j].to(device).float(), "forward"), m).item()
        seq_kd[name] = torch.cat(kd)
        out[name] = {"kl_donor": (seq_kd[name].sum() / ntok_seq.sum()).item(),
                     **({"kl_teacher": kt / ntok_seq.sum().item()} if teacher_logits is not None else {})}
    kb = out["base"]["kl_donor"]
    g = torch.Generator().manual_seed(seed)
    n = len(ntok_seq)
    idx = torch.randint(0, n, (n_boot, n), generator=g) if n_boot else None
    for name, v in out.items():
        v["recovery"] = 1 - v["kl_donor"] / kb if kb > 0 else float("nan")
        if idx is not None and kb > 0:
            r = (1 - seq_kd[name][idx].sum(1) / seq_kd["base"][idx].sum(1).clamp_min(1e-30)).sort().values
            v["recovery_lo"], v["recovery_hi"] = r[int(0.025 * n_boot)].item(), r[int(0.975 * n_boot) - 1].item()
        if teacher_logits is not None:
            tb, td = out["base"]["kl_teacher"], out["donor"]["kl_teacher"]
            v["teacher_recovery"] = (tb - v["kl_teacher"]) / (tb - td) if abs(tb - td) > 1e-9 else float("nan")
    return out
