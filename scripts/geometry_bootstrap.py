"""Phase 2A confidence intervals for the J-lens geometry comparison.

Same quantities as compare_models.py part A (linear CKA between token Gram matrices
of unit J-lens vectors, student layer vs the teacher layer at the same relative
depth). Reported per model: mean CKA with the teacher in the early (<38%), band
(38-92%) and late (>92%) depth ranges, the logit-lens CKA, and for each Base /
distilled pair the difference (distilled - Base).

Uncertainty over the choice of tokens, by half-sampling: B random subsets of n/2
tokens *without* replacement (the bootstrap with replacement duplicates tokens,
which inflates Gram similarity and biases CKA upward). The same subset is used for
every model in a draw, so differences are paired. The 95% interval is
point +- 1.96 * sd_half * sqrt(1/2) (the variance of a sqrt(n)-consistent
statistic scales as 1/n). As a robustness check, a second, disjoint-by-design
token set (random word-like tokens only, a different seed, no eval-set words)
gives a second point estimate.
"""

from __future__ import annotations

import argparse
import json
import os

import jlens
import torch
import transformers
from compare_models import read_w_eff, token_set

RANGES = {"early": (0.0, 0.38), "band": (0.38, 0.92), "late": (0.92, 1.01)}


def unit_grams(sp, S, device):
    """{layer: Gram} for unit J-lens vectors over tokens S, plus "logit"; and depths."""
    W, n_layers = read_w_eff(sp["hf"])
    WS = W[S].to(device)
    lens = jlens.JacobianLens.load(sp["lens"])
    grams = {}
    for l in lens.source_layers:
        U = WS @ lens.jacobians[l].to(device).float()
        U = U / U.norm(dim=-1, keepdim=True)
        grams[l] = U @ U.T
    U0 = WS / WS.norm(dim=-1, keepdim=True)
    grams["logit"] = U0 @ U0.T
    return grams, {l: l / (n_layers - 1) for l in lens.source_layers}


def center(K):
    return K - K.mean(0, keepdim=True) - K.mean(1, keepdim=True) + K.mean()


def cka_sub(K1, K2, idx):
    A, B = center(K1[idx][:, idx]), center(K2[idx][:, idx])
    return ((A * B).sum() / (A.norm() * B.norm())).item()


def summarize(values, point):
    mean = sum(values) / len(values)
    sd = (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5
    half = 1.96 * sd * 0.5 ** 0.5
    return {"point": point, "lo": point - half, "hi": point + half, "sd_half": sd}


def random_token_set(tok, n, seed, exclude):
    """n random word-like ASCII tokens (>= 3 chars), excluding ``exclude``."""
    import random

    from jlens.vis import _meaningful_token_mask

    mask = _meaningful_token_mask(tok, len(tok), torch.device("cpu"))
    pool = [i for i in mask.nonzero()[:, 0].tolist()
            if tok.decode([i]).strip().isascii() and len(tok.decode([i]).strip()) >= 3 and i not in exclude]
    random.Random(seed).shuffle(pool)
    return pool[:n]


@torch.no_grad()
def run(specs, S, B, device, seed):
    teacher = next(sp for sp in specs if sp["role"] == "teacher")
    grams, depth = {}, {}
    for sp in specs:
        grams[sp["name"]], depth[sp["name"]] = unit_grams(sp, S, device)
        print(f"  grams: {sp['name']}", flush=True)
    tname = teacher["name"]
    t_layers = [k for k in grams[tname] if k != "logit"]

    def matched(name):
        return {l: min(t_layers, key=lambda t: abs(depth[tname][t] - depth[name][l]))
                for l in grams[name] if l != "logit"}

    # quantities as functions of a token index set; each returns {key: value}
    def measures(idx):
        out = {}
        for sp in specs:
            n = sp["name"]
            if n == tname:
                continue
            m = matched(n)
            per_layer = {l: cka_sub(grams[n][l], grams[tname][t], idx) for l, t in m.items()}
            for r, (lo, hi) in RANGES.items():
                xs = [v for l, v in per_layer.items() if lo <= depth[n][l] < hi]
                out[f"{n}|{r}"] = sum(xs) / len(xs)
            out[f"{n}|logit"] = cka_sub(grams[n]["logit"], grams[tname]["logit"], idx)
        for sp in specs:
            if sp.get("distilled"):
                b, d = sp["name"], sp["distilled"]
                for r in [*RANGES, "logit"]:
                    out[f"delta:{d}-{b}|{r}"] = out[f"{d}|{r}"] - out[f"{b}|{r}"]
        return out

    n = len(S)
    full = measures(torch.arange(n, device=device))
    if B == 0:
        return {k: {"point": v} for k, v in full.items()}
    draws = {k: [] for k in full}
    gen = torch.Generator(device=device).manual_seed(seed)
    for i in range(B):
        idx = torch.randperm(n, device=device, generator=gen)[: n // 2]
        for k, v in measures(idx).items():
            draws[k].append(v)
        if (i + 1) % 50 == 0:
            print(f"  bootstrap {i + 1}/{B}", flush=True)
    return {k: summarize(draws[k], full[k]) for k in full}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--specs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-8B")
    parser.add_argument("--n_tokens", type=int, default=2000)
    parser.add_argument("--B", type=int, default=500)
    args = parser.parse_args()
    with open(args.specs) as f:
        specs = json.load(f)
    tok = transformers.AutoTokenizer.from_pretrained(args.tokenizer)
    results = {}
    S0 = token_set(tok, args.n_tokens, seed=0)
    S1 = random_token_set(tok, args.n_tokens, seed=1, exclude=set(S0))
    for name, S, B in [("main", S0, args.B), ("disjoint_random", S1, 0)]:
        print(f"== token set {name} ({len(S)} tokens)", flush=True)
        results[name] = run(specs, S, B, "cuda", 0)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"B": args.B, "n_tokens": args.n_tokens, "ranges": RANGES, "results": results}, f, indent=1)

    r0, r1 = results["main"], results["disjoint_random"]
    print(f"\n{'quantity':>34} | {'CKA':>6} [95% CI]        | other token set")
    for k, v in r0.items():
        print(f"{k:>34} | {v['point']:>6.3f} [{v['lo']:.3f}, {v['hi']:.3f}] | {r1[k]['point']:.3f}")


if __name__ == "__main__":
    main()
