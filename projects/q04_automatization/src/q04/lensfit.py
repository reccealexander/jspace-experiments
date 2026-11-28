"""Small J-lens refits and lens-drift metrics.

``fit_lens`` runs jlens's own per-prompt estimator (``jacobian_for_prompt``, the
same one ``scripts/fit_lens.py`` uses) and also keeps the even- and odd-prompt
half means, so one fit gives both a lens and its own sampling-noise floor.

``drift_metrics(A, B)`` compares two lenses on the layers they share: matrix
cosine, relative Frobenius difference, and the mean cosine of the J-lens vectors
``u_w = J^T (g * W_U[w])`` for a token set (the bridge countries), which is what
swaps and ablations actually use.
"""

from __future__ import annotations

import json
import os
import time

import torch
from jlens.fitting import jacobian_for_prompt
from jlens.lens import JacobianLens


def fit_lens(model, prompts, source_layers, *, dim_batch=16, max_seq_len=128, max_chars=2000,
             progress_path=None, log=print):
    """Returns (lens, half_even, half_odd). Resumable through ``progress_path``
    (a torch file holding the running sums)."""
    d = model.d_model
    sums = {k: {l: torch.zeros(d, d) for l in source_layers} for k in ("all", "even", "odd")}
    counts = {"all": 0, "even": 0, "odd": 0}
    start = 0
    if progress_path and os.path.exists(progress_path):
        st = torch.load(progress_path, map_location="cpu", weights_only=False)
        sums, counts, start = st["sums"], st["counts"], st["next"]
        log(f"[lensfit] resuming at prompt {start}")
    for i in range(start, len(prompts)):
        t0 = time.perf_counter()
        try:
            J, _, _ = jacobian_for_prompt(model, prompts[i][:max_chars], source_layers, dim_batch=dim_batch,
                                          max_seq_len=max_seq_len)
        except ValueError as exc:
            log(f"[lensfit] skip prompt {i}: {exc}")
            continue
        half = "even" if i % 2 == 0 else "odd"
        for l in source_layers:
            sums["all"][l] += J[l]
            sums[half][l] += J[l]
        counts["all"] += 1
        counts[half] += 1
        log(f"[lensfit] prompt {i + 1}/{len(prompts)} {time.perf_counter() - t0:.1f}s")
        if progress_path:
            tmp = progress_path + ".tmp"
            torch.save({"sums": sums, "counts": counts, "next": i + 1}, tmp)
            os.replace(tmp, progress_path)

    def mk(k):
        n = max(counts[k], 1)
        return JacobianLens({l: s / n for l, s in sums[k].items()}, n_prompts=counts[k], d_model=d)

    return mk("all"), mk("even"), mk("odd")


def token_vectors(model, prompts, layers, cotangents: torch.Tensor, *, batch: int = 16, max_seq_len: int = 128,
                  max_chars: int = 2000, skip_first: int = 16):
    """Refit only the J-lens vectors ``u_w = c_w^T J_l`` for a few tokens, with
    ``c_w = g * W_U[w]`` the rows of ``cotangents`` [k, d].

    Same estimator as ``jlens.fitting.jacobian_for_prompt`` (cotangent at every
    valid target position of the final block, gradient averaged over valid source
    positions, mean over prompts), but one backward pass per ``batch`` tokens
    instead of one per ``batch`` of the d_model output dimensions: about 3 passes
    for 48 countries vs 160 for a full 4B fit. Returns ({layer: [k, d]}, n_prompts)."""
    from jlens.fitting import valid_position_mask
    from jlens.hooks import ActivationRecorder

    final = model.n_layers - 1
    k, d = cotangents.shape
    sums = {l: torch.zeros(k, d) for l in layers}
    n = 0
    for prompt in prompts:
        ids = model.encode(prompt[:max_chars], max_length=max_seq_len)
        mask = valid_position_mask(ids.shape[1], skip_first=skip_first)
        pos = mask.nonzero(as_tuple=True)[0]
        if len(pos) == 0:
            continue
        for start in range(0, k, batch):
            c = cotangents[start:start + batch]
            b = c.shape[0]
            with ActivationRecorder(model.layers, at=[*layers, final], start_graph_at=min(layers)) as rec, \
                    torch.enable_grad():
                model.forward(ids.expand(b, -1))
                tgt = rec.activations[final]
                cot = torch.zeros_like(tgt)
                p_dev = pos.to(tgt.device)
                cot[:, p_dev, :] = c.to(tgt.device, tgt.dtype)[:, None, :]
                grads = torch.autograd.grad(tgt, [rec.activations[l] for l in layers], grad_outputs=cot)
            for l, g in zip(layers, grads):
                sums[l][start:start + b] += g[:, pos.to(g.device)].float().mean(1).cpu()
            del grads, tgt, cot
        n += 1
    return {l: s / max(n, 1) for l, s in sums.items()}, n


def _cos(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return (a @ b / (a.norm() * b.norm()).clamp_min(1e-30)).item()


def drift_metrics(A: JacobianLens, B: JacobianLens, W_eff: torch.Tensor, token_ids, layers=None) -> dict:
    layers = layers or sorted(set(A.source_layers) & set(B.source_layers))
    W = W_eff[token_ids].float().cpu()
    out = {"layers": layers, "matrix_cos": [], "rel_frob": [], "token_vec_cos": []}
    for l in layers:
        Ja, Jb = A.jacobians[l].float(), B.jacobians[l].float()
        out["matrix_cos"].append(_cos(Ja, Jb))
        out["rel_frob"].append(((Ja - Jb).norm() / Ja.norm()).item())
        ua, ub = W @ Ja, W @ Jb
        c = torch.nn.functional.cosine_similarity(ua, ub, dim=-1)
        out["token_vec_cos"].append(c.mean().item())
    for k in ("matrix_cos", "rel_frob", "token_vec_cos"):
        out[k + "_mean"] = sum(out[k]) / len(out[k])
    return out


@torch.no_grad()
def readout_agreement(model, A: JacobianLens, B: JacobianLens, W_eff, texts, layers, max_seq_len=128):
    """Top-1 J-lens readout agreement between two lenses on the model's own residuals."""
    from jlens.hooks import ActivationRecorder

    agree, n = 0, 0
    for text in texts:
        ids = model.encode(text[:2000], max_length=max_seq_len)
        with ActivationRecorder(model.layers, at=layers) as rec:
            model.forward(ids)
        for l in layers:
            h = rec.activations[l][0, 16:-1].float()
            dev = W_eff.device
            ra = (h.to(dev) @ A.jacobians[l].to(dev).T) @ W_eff.T
            rb = (h.to(dev) @ B.jacobians[l].to(dev).T) @ W_eff.T
            agree += int((ra.argmax(-1) == rb.argmax(-1)).sum())
            n += h.shape[0]
    return agree / max(n, 1)


def freeze_decision(swap_frozen: float, swap_refit: float, token_cos_swap_window: float,
                    max_abs_swap_diff: float = 0.05, min_token_cos: float = 0.98) -> dict:
    """Pre-registered rule: keep the frozen base lens for every checkpoint if J-swap
    success with the refit lens differs by at most ``max_abs_swap_diff`` and the
    bridge-vector cosine (base vs checkpoint refit, paired prompts) is at least
    ``min_token_cos`` over the swap window."""
    diff = swap_refit - swap_frozen
    ok = abs(diff) <= max_abs_swap_diff and token_cos_swap_window >= min_token_cos
    return {"swap_frozen": swap_frozen, "swap_refit": swap_refit, "swap_diff": diff,
            "token_cos_swap_window": token_cos_swap_window, "freeze_ok": bool(ok),
            "rule": f"|diff| <= {max_abs_swap_diff} and token_cos >= {min_token_cos}"}


def write_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)
