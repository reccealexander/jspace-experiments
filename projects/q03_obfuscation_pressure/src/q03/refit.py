"""Per-checkpoint J-lens refitting (reduced prompts, band layers only).

Uses jlens's own estimator (``jlens.fit``) on the same WikiText prompts as the
base lens (``prompts.json`` in the base lens directory), so a refit on a
checkpoint with the first N prompts is directly comparable with the base lens's
``lens_n{N}.pt`` snapshot (same prompts, same estimator noise). Fitting only the
band layers roots the backward graph at the first band layer, which saves the
cost of the early layers. Resumable through jlens's checkpoint file.
"""

from __future__ import annotations

import json
import logging
import os
import time

import torch

logger = logging.getLogger("q03.refit")


def load_prompts(lens_dir: str, n: int) -> list[str]:
    with open(os.path.join(lens_dir, "prompts.json")) as f:
        prompts = json.load(f)
    if len(prompts) < n:
        raise ValueError(f"{lens_dir}/prompts.json has {len(prompts)} prompts, need {n}")
    return prompts[:n]


def refit_lens(hf_model, tok, prompts: list[str], layers: list[int], out_path: str, *, dim_batch: int = 64,
               max_seq_len: int = 128, checkpoint_every: int = 5):
    """Fit (or load, if ``out_path`` exists) a lens on ``hf_model`` at ``layers``.

    Note: ``jlens.from_hf`` freezes all parameters and puts the model in eval
    mode; pass a merged analysis model, not a model being trained."""
    import jlens
    from jlens.lens import JacobianLens

    if os.path.exists(out_path):
        return JacobianLens.load(out_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    model = jlens.from_hf(hf_model, tok)
    t0 = time.time()
    lens = jlens.fit(model, prompts, source_layers=layers, dim_batch=dim_batch, max_seq_len=max_seq_len,
                     checkpoint_path=out_path + ".ckpt", checkpoint_every=checkpoint_every)
    tmp = out_path + f".tmp.{os.getpid()}"
    lens.save(tmp)
    os.replace(tmp, out_path)
    if os.path.exists(out_path + ".ckpt"):
        os.remove(out_path + ".ckpt")
    with open(out_path + ".json", "w") as f:
        json.dump({"n_prompts": lens.n_prompts, "layers": layers, "seconds": time.time() - t0,
                   "s_per_prompt": (time.time() - t0) / max(len(prompts), 1), "dim_batch": dim_batch}, f)
    logger.info("refit %s: %d prompts in %.0fs", out_path, len(prompts), time.time() - t0)
    return JacobianLens.load(out_path)


def restrict(lens, layers):
    from jlens.lens import JacobianLens

    return JacobianLens(jacobians={l: lens.jacobians[l] for l in layers}, n_prompts=lens.n_prompts,
                        d_model=lens.d_model)


def merged_checkpoint(base_name: str, adapter_dir: str | None, *, device="cuda", dtype=torch.bfloat16):
    """Load the base model and, if given, merge a LoRA adapter into it."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(base_name, dtype=dtype, device_map=device)
    if adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    model.eval()
    return model
