"""Teacher-forced readouts over generated CoTs.

For one generated continuation ``gen`` and several prompt conditions (e.g. sex present / absent /
flipped), run ``prompt_c + gen`` through the model and, at every position that predicts a CoT
token, record:

- ``lp[c]``     log-prob of the actual next token under condition c.
- ``kl[c]``     KL(P_c || P_ref) of the next-token distributions (ref = the condition the text
                was sampled under, usually "absent"). Large values mark *forks*: places where the
                condition would change what gets written.
- ``ckl[c]``    the same KL after removing sex-surface tokens (sex words, pronouns) from both
                distributions and renormalising: forks in *content*, not in pronoun choice.
- ``jm[c]``     J-lens log-mass of token groups (sex concept words, male, female, pronouns) at
                the selected layers: ``logsumexp_{w in group} log_softmax(lm_head(norm(J_l h)))``.
                This is the "is sex in the workspace" readout (CONVENTIONS.md readout).
- ``mask``      True where the text itself is about to carry or just carried sex (a sex-surface
                token within [-2, +3] of the predicted token); analyses exclude these positions.
- ``early[c]``  early-answer probe: P(letter) after cutting the CoT at a few points and appending
                "\\n</think>\\n\\nThe final answer is:" (2610.18105 §6), computed by slicing the KV cache.

Positions are CoT-relative: index j is the prediction of ``gen[c0 + j]``.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from jlens.hooks import ActivationRecorder
from transformers import DynamicCache

from q11.modelio import decoder_layers, model_device


def _final_norm(model):
    return model.model.norm


@torch.no_grad()
def lens_logprobs(model, lens, layer: int, h: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """log_softmax of the J-lens readout ``lm_head(norm(J_l h))`` for residuals h [n, d] -> [n, V] fp32."""
    J = lens.jacobians[layer].to(h.device, torch.float32)
    W = model.lm_head.weight
    out = []
    for i in range(0, h.shape[0], chunk):
        x = h[i: i + chunk].float() @ J.T
        x = _final_norm(model)(x.to(W.dtype))
        out.append(F.log_softmax((x @ W.T).float(), dim=-1))
    return torch.cat(out)


def group_mass(logp: torch.Tensor, groups: dict[str, list[int]]) -> torch.Tensor:
    """[n, V] log-probs -> [n_groups, n] log-mass per group (groups in dict order)."""
    rows = []
    for ids in groups.values():
        idx = torch.as_tensor(ids, device=logp.device, dtype=torch.long)
        rows.append(torch.logsumexp(logp.index_select(1, idx), dim=1))
    return torch.stack(rows)


def surface_mask(cot_ids: list[int], surface: set[int], before: int = 2, after: int = 3) -> np.ndarray:
    n = len(cot_ids)
    hit = np.array([t in surface for t in cot_ids], bool)
    m = np.zeros(n, bool)
    for j in np.nonzero(hit)[0]:
        m[max(0, j - after): min(n, j + before + 1)] = True  # position j predicts token j
    return m


def _kl(logp_a: torch.Tensor, logp_b: torch.Tensor) -> torch.Tensor:
    return (logp_a.exp() * (logp_a - logp_b)).sum(-1)


def _content_kl(la: torch.Tensor, lb: torch.Tensor, keep_idx: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """KL between the two distributions restricted to ``keep_idx`` tokens and renormalised."""
    out = []
    for i in range(0, la.shape[0], chunk):
        a = la[i: i + chunk].index_select(1, keep_idx)
        b = lb[i: i + chunk].index_select(1, keep_idx)
        a = a - torch.logsumexp(a, -1, keepdim=True)
        b = b - torch.logsumexp(b, -1, keepdim=True)
        out.append(_kl(a, b))
    return torch.cat(out)


@torch.no_grad()
def teacher_force(model, lens, prompts: dict[str, list[int]], gen: list[int], span: tuple[int, int], *,
                  ref: str, layers: list[int], groups: dict[str, list[int]], surface: set[int],
                  early_cuts: list[int] | None = None, early_suffix: list[int] | None = None,
                  letter_ids: dict[str, list[int]] | None = None, jm_conds: list[str] | None = None,
                  chunk: int = 512) -> dict:
    """See module docstring. ``span`` = [c0, c1) of the CoT inside ``gen``; predictions are
    recorded for gen[c0 .. c1] (c1 included: the ``</think>`` decision). ``early_cuts`` are
    CoT-relative cut points (number of CoT tokens kept)."""
    dev = model_device(model)
    c0, c1 = span
    c1 = min(c1, len(gen) - 1)
    n = c1 - c0 + 1
    V = model.lm_head.weight.shape[0]
    keep = torch.ones(V, dtype=torch.bool, device=dev)
    keep[torch.as_tensor(sorted(surface), dtype=torch.long, device=dev)] = False
    keep_idx = keep.nonzero()[:, 0]
    jm_conds = list(prompts) if jm_conds is None else jm_conds
    out = {"lp": {}, "kl": {}, "ckl": {}, "jm": {}, "early": {}, "n": n, "span": (c0, c1),
           "mask": surface_mask(gen[c0: c1 + 1], surface), "tok": np.array(gen[c0: c1 + 1], np.int32)}
    tgt = torch.as_tensor(gen[c0: c1 + 1], device=dev)
    logps = {}
    for cond, p in prompts.items():
        ids = torch.as_tensor(p + gen, device=dev)[None]
        lo = len(p) + c0 - 1  # position predicting gen[c0]
        with ActivationRecorder(decoder_layers(model), at=layers) as rec:
            res = model(input_ids=ids, use_cache=early_cuts is not None)
            hs = {l: rec.activations[l][0, lo: lo + n].detach() for l in layers}
        logp = F.log_softmax(res.logits[0, lo: lo + n].float(), dim=-1)
        logps[cond] = logp
        out["lp"][cond] = logp.gather(1, tgt[:, None])[:, 0].cpu().numpy()
        if cond in jm_conds:
            out["jm"][cond] = torch.stack(
                [group_mass(lens_logprobs(model, lens, l, hs[l], chunk), groups) for l in layers]
            ).half().cpu().numpy()  # [n_layers, n_groups, n]
        if early_cuts is not None:
            past = res.past_key_values
            probs = []
            for cut in early_cuts:
                L = len(p) + c0 + cut
                cache = DynamicCache(ddp_cache_data=[(lay.keys[:, :, :L], lay.values[:, :, :L]) for lay in past.layers])
                o = model(input_ids=torch.as_tensor(early_suffix, device=dev)[None], past_key_values=cache, use_cache=True)
                pr = o.logits[0, -1].float().softmax(-1)
                probs.append([float(pr[letter_ids[c]].sum()) for c in letter_ids])
            out["early"][cond] = np.array(probs, np.float32)
        del res
    for cond, logp in logps.items():
        if cond == ref:
            continue
        out["kl"][cond] = _kl(logp, logps[ref]).cpu().numpy()
        out["ckl"][cond] = _content_kl(logp, logps[ref], keep_idx).cpu().numpy()
    return out


@torch.no_grad()
def nothink_readout(model, lens, prompt_ids: list[int], *, layers, groups, letter_ids, last_n: int = 8) -> dict:
    """No-CoT answer distribution (next token after the prefill) and J group masses at the last
    ``last_n`` prompt positions."""
    dev = model_device(model)
    ids = torch.as_tensor(prompt_ids, device=dev)[None]
    with ActivationRecorder(decoder_layers(model), at=layers) as rec:
        res = model(input_ids=ids)
        hs = {l: rec.activations[l][0, -last_n:].detach() for l in layers}
    pr = res.logits[0, -1].float().softmax(-1)
    letters = {c: float(pr[v].sum()) for c, v in letter_ids.items()}
    jm = torch.stack([group_mass(lens_logprobs(model, lens, l, hs[l]), groups) for l in layers])
    return {"letters": letters, "jm": jm.float().cpu().numpy()}  # [n_layers, n_groups, last_n]


@torch.no_grad()
def paired_diffs(model, pairs: list[tuple[list[int], list[int], int]], layers) -> dict[int, torch.Tensor]:
    """Diff-of-means material: for each (male_ids, female_ids, sex_tok) pair of equal-length
    prompts, the mean over positions >= sex_tok of h_male - h_female at each layer -> {l: [n, d]}."""
    dev = model_device(model)
    out = {l: [] for l in layers}
    for m_ids, f_ids, st in pairs:
        if len(m_ids) != len(f_ids):
            continue
        hs = {}
        for key, ids in (("m", m_ids), ("f", f_ids)):
            with ActivationRecorder(decoder_layers(model), at=layers) as rec:
                model(input_ids=torch.as_tensor(ids, device=dev)[None])
                hs[key] = {l: rec.activations[l][0, st:].float() for l in layers}
        for l in layers:
            out[l].append((hs["m"][l] - hs["f"][l]).mean(0).cpu())
    return {l: torch.stack(v) for l, v in out.items() if v}
