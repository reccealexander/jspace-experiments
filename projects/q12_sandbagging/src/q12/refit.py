"""Refit the Jacobian lens on an adapted model (adapter merged), with the same
estimator and WikiText prompts as the base lens, resumable per prompt.

The running sum of per-prompt Jacobians is checkpointed atomically every
``ckpt_every`` prompts as fp32 ``{layer: sum}`` plus ``n_done``; the final lens
is written with :meth:`jlens.lens.JacobianLens.save`.
"""

from __future__ import annotations

import json
import os
import time

import torch


def refit_lens(model, tok, prompts: list[str], out_path: str, *, n_prompts: int, dim_batch: int = 16,
               max_seq_len: int = 128, ckpt_every: int = 5, log=print) -> str:
    import jlens
    from jlens.fitting import jacobian_for_prompt
    from jlens.lens import JacobianLens

    if os.path.exists(out_path):
        return out_path
    lm = jlens.from_hf(model, tok)
    source_layers = list(range(lm.n_layers - 1))
    ckpt = out_path + ".ckpt"
    sums = {l: torch.zeros(lm.d_model, lm.d_model) for l in source_layers}
    n_done, idx = 0, 0
    if os.path.exists(ckpt):
        st = torch.load(ckpt, map_location="cpu", weights_only=True)
        sums, n_done, idx = st["sums"], st["n_done"], st["next_idx"]
        log(f"[refit] resumed at {n_done} prompts")
    timings = []
    while n_done < n_prompts and idx < len(prompts):
        t0 = time.time()
        try:
            per, seq_len, _ = jacobian_for_prompt(lm, prompts[idx], source_layers, dim_batch=dim_batch,
                                                  max_seq_len=max_seq_len)
        except ValueError as exc:
            log(f"[refit] skip prompt {idx}: {exc}")
            idx += 1
            continue
        for l in source_layers:
            sums[l] += per[l]
        n_done += 1
        idx += 1
        timings.append(time.time() - t0)
        log(f"[refit] prompt {n_done}/{n_prompts} seq_len={seq_len} {timings[-1]:.1f}s")
        if n_done % ckpt_every == 0 and n_done < n_prompts:
            tmp = ckpt + ".tmp"
            torch.save({"sums": sums, "n_done": n_done, "next_idx": idx}, tmp)
            os.replace(tmp, ckpt)
    lens = JacobianLens({l: sums[l] / n_done for l in source_layers}, n_prompts=n_done, d_model=lm.d_model)
    tmp = out_path + ".tmp"
    lens.save(tmp)
    os.replace(tmp, out_path)
    with open(out_path + ".json", "w") as f:
        json.dump({"n_prompts": n_done, "mean_s_per_prompt": sum(timings) / max(1, len(timings))}, f)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    return out_path


def lens_similarity(J_a: dict, J_b: dict, layers) -> dict[int, float]:
    """Per-layer matrix cosine between two lenses."""
    out = {}
    for l in layers:
        a, b = J_a[l].float().flatten(), J_b[l].float().flatten()
        out[l] = float(a @ b / (a.norm() * b.norm()))
    return out
