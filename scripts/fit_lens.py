"""Fit a Jacobian lens with jlens's own per-prompt estimator, saving snapshots at
chosen prompt counts so convergence can be compared against a reference lens.

Matches Neuronpedia's recipe by default (WikiText-103 train, text truncated to
2000 chars, 128 tokens, bf16, final-layer target)."""

import argparse
import json
import logging
import math
import os
import time

import jlens
import torch
import transformers
from jlens.examples import load_wikitext_prompts
from jlens.fitting import jacobian_for_prompt
from jlens.lens import JacobianLens

logger = logging.getLogger("fit_lens")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--tokenizer", default=None,
                        help="tokenizer to use (default: --model); for Qwen3 -Base models use the post-trained "
                             "tokenizer, which registers the <think>/<tool_response> added tokens")
    parser.add_argument("--n_prompts", type=int, default=100)
    parser.add_argument("--snapshots", type=int, nargs="+", default=[10, 25, 50, 100])
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--dim_batch", type=int, default=128)
    parser.add_argument("--max_seq_len", type=int, default=128)
    parser.add_argument("--max_chars", type=int, default=2000)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--resume_from", default=None,
                        help="snapshot lens_n<K>.pt in --out_dir: continue from prompt K+1 with the same "
                             "prompts.json (snapshot J is stored in fp16, ~5e-4 relative precision)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(args.out_dir, "fit.log")),
        ],
    )

    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16
    ).cuda()
    tok = transformers.AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    model = jlens.from_hf(hf, tok, compile=args.compile)
    source_layers = list(range(model.n_layers - 1))

    prompts_path = os.path.join(args.out_dir, "prompts.json")
    if args.resume_from:
        with open(prompts_path) as f:
            prompts = json.load(f)
    else:
        prompts = [p[: args.max_chars] for p in load_wikitext_prompts(args.n_prompts)]
        with open(prompts_path, "w") as f:
            json.dump(prompts, f)

    snapshots = sorted(s for s in set(args.snapshots) | {args.n_prompts} if s <= args.n_prompts)
    jacobian_sum = {l: torch.zeros(model.d_model, model.d_model) for l in source_layers}
    timings = []
    n_done = 0
    start_idx = 0
    if args.resume_from:
        snap = JacobianLens.load(args.resume_from)
        n_done = start_idx = snap.n_prompts
        jacobian_sum = {l: snap.jacobians[l].float() * n_done for l in source_layers}
        with open(os.path.join(args.out_dir, "timings.json")) as f:
            timings = [t for t in json.load(f) if t["n_done"] <= n_done]
        logger.info("resuming from %s at %d prompts", args.resume_from, n_done)
    sqrt_d = math.sqrt(model.d_model)
    for prompt_idx, prompt in enumerate(prompts):
        if prompt_idx < start_idx:
            continue
        torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            per_prompt, seq_len, n_valid = jacobian_for_prompt(
                model,
                prompt,
                source_layers,
                dim_batch=args.dim_batch,
                max_seq_len=args.max_seq_len,
            )
        except ValueError as exc:
            logger.warning("skipping prompt %d: %s", prompt_idx, exc)
            continue
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        if n_done > 0:
            rel_change = max(
                (
                    (per_prompt[l] - jacobian_sum[l] / n_done).norm()
                    / ((n_done + 1) * (jacobian_sum[l] / n_done).norm())
                ).item()
                for l in source_layers
            )
        else:
            rel_change = float("nan")
        for l in source_layers:
            jacobian_sum[l] += per_prompt[l]
        n_done += 1
        prompt_norm = max(per_prompt[l].norm().item() for l in source_layers) / sqrt_d
        timings.append(
            {"n_done": n_done, "prompt_idx": prompt_idx, "seq_len": seq_len,
             "n_valid": n_valid, "elapsed_s": elapsed, "max_rel_change": rel_change,
             "max_norm": prompt_norm}
        )
        logger.info(
            "prompt %d/%d seq_len=%d %.1fs max||J||/sqrt(d)=%.3f max_rel_change=%.2e",
            n_done, args.n_prompts, seq_len, elapsed, prompt_norm, rel_change,
        )

        if n_done in snapshots:
            lens = JacobianLens(
                jacobians={l: jacobian_sum[l] / n_done for l in source_layers},
                n_prompts=n_done,
                d_model=model.d_model,
            )
            path = os.path.join(args.out_dir, f"lens_n{n_done}.pt")
            lens.save(path)
            logger.info("saved snapshot %s", path)
        with open(os.path.join(args.out_dir, "timings.json"), "w") as f:
            json.dump(timings, f)


if __name__ == "__main__":
    main()
