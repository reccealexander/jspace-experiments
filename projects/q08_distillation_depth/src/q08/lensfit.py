"""Resumable J-lens fit for a local checkpoint. It uses the same estimator and
recipe as ``scripts/fit_lens.py`` (``jlens.fitting.jacobian_for_prompt``,
128 tokens, bf16, final-block target, all source layers).

Why a wrapper: ``fit_lens.py`` loads with ``.cuda()`` (which CONVENTIONS warns
against) and only snapshots at fixed counts. Here the running sum is saved every
``save_every`` prompts, so a job can resume.

Pairing: every lens in this project is fitted on the *same* prompt list, the
first ``n`` prompts of ``lenses/ours/qwen3-0.6b/prompts.json``. That is the list
behind the existing Qwen3-0.6B and 1.7B(-Base) ``lens_n100.pt`` snapshots. Pairing
cancels most of the prompt-sampling noise in student-vs-base comparisons
(results/prelim/lens_noise_paired.json: the paired n=100 per-layer CKA is within
0.008 of n=466, while unpaired differs by up to 0.04).
"""

from __future__ import annotations

import json
import os
import time

import torch

DEFAULT_PROMPTS = "lenses/ours/qwen3-0.6b/prompts.json"


def load_prompts(path=DEFAULT_PROMPTS, start=0, n=100):
    with open(path) as f:
        return json.load(f)[start : start + n]


def fit_lens_local(model, tok, prompts: list[str], out_path: str, *, dim_batch=128, max_seq_len=128,
                   save_every=10, log=print):
    """Fit and save a ``jlens.JacobianLens`` to ``out_path``, resuming from
    ``out_path + '.partial'`` if present. ``model`` is a loaded HF ``*ForCausalLM``
    (bf16); it is wrapped with ``jlens.from_hf``, which sets requires_grad False.
    Returns the lens."""
    import jlens
    from jlens.fitting import jacobian_for_prompt
    from jlens.lens import JacobianLens

    if os.path.exists(out_path):
        return JacobianLens.load(out_path)
    lm = jlens.from_hf(model, tok)
    layers = list(range(lm.n_layers - 1))
    partial = out_path + ".partial"
    if os.path.exists(partial):
        st = torch.load(partial, map_location="cpu", weights_only=True)
        sums, n_done, next_idx = st["sums"], st["n_done"], st["next_idx"]
        log(f"[lensfit] resume {out_path} at prompt {next_idx} ({n_done} used)")
    else:
        sums, n_done, next_idx = {l: torch.zeros(lm.d_model, lm.d_model) for l in layers}, 0, 0
    timings = []
    for i in range(next_idx, len(prompts)):
        t0 = time.perf_counter()
        try:
            J, _, _ = jacobian_for_prompt(lm, prompts[i], layers, dim_batch=dim_batch, max_seq_len=max_seq_len)
        except ValueError as exc:  # prompt too short: skipped exactly as fit_lens.py does
            log(f"[lensfit] skip prompt {i}: {exc}")
            J = None
        if J is not None:
            for l in layers:
                sums[l] += J[l]
            n_done += 1
        timings.append(time.perf_counter() - t0)
        if (i + 1) % save_every == 0 and i + 1 < len(prompts):
            tmp = partial + ".tmp"
            torch.save({"sums": sums, "n_done": n_done, "next_idx": i + 1}, tmp)
            os.replace(tmp, partial)
            log(f"[lensfit] {out_path}: {i + 1}/{len(prompts)} prompts, {sum(timings) / len(timings):.1f}s/prompt")
    if n_done == 0:
        raise RuntimeError("no usable prompts")
    lens = JacobianLens(jacobians={l: sums[l] / n_done for l in layers}, n_prompts=n_done, d_model=lm.d_model)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    lens.save(out_path + ".tmp")
    os.replace(out_path + ".tmp", out_path)
    if os.path.exists(partial):
        os.remove(partial)
    with open(out_path + ".timing.json", "w") as f:
        json.dump({"n_prompts": n_done, "s_per_prompt": sum(timings) / max(1, len(timings))}, f)
    return lens
