"""Lens-refit noise floor for J-lens geometry (CPU, uses existing lens snapshots).

Saved snapshots are running means over the same prompt order, so disjoint-prompt
lenses can be recovered exactly:  J(a+1..b) = (b*J_b - a*J_a) / (b - a).
For each model and layer: CKA between unit J-lens vector Grams (Phase-2 metric,
2000 tokens) of two lenses fitted on DISJOINT prompt sets. 1 - CKA is the
lens-estimation noise that any student-vs-base geometry difference must exceed.

usage: python projects/q08_distillation_depth/scripts/lens_noise.py --out <json>
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, "scripts")
from compare_models import centered_gram, cka, read_w_eff, token_set  # noqa: E402

import transformers  # noqa: E402


def load_J(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    return {l: J.float() for l, J in ck["J"].items()}, ck["n_prompts"]


def disjoint(Ja, na, Jb, nb):
    return {l: (nb * Jb[l] - na * Ja[l]) / (nb - na) for l in Ja}


def grams(WS, J):
    out = {}
    for l, M in J.items():
        U = WS @ M
        out[l] = centered_gram(U / U.norm(dim=-1, keepdim=True))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n_tokens", type=int, default=2000)
    a = p.parse_args()
    tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    S = token_set(tok, a.n_tokens)
    res = {}
    plans = {
        "qwen3-0.6b": ("Qwen/Qwen3-0.6B", [("n1-100", "n101-466", 100, 466)]),
        "qwen3-1.7b": ("Qwen/Qwen3-1.7B", [("n1-100", "n101-200", 100, 200), ("n1-100", "n101-466", 100, 466)]),
        "qwen3-1.7b-base": ("Qwen/Qwen3-1.7B-Base", [("n1-100", "n101-466", 100, 466)]),
    }
    WS_cache = {}
    for name, (hf, comps) in plans.items():
        W, n_layers = read_w_eff(hf)
        WS = W[S].clone()
        del W
        WS_cache[name] = WS
        d = f"lenses/ours/{name}"
        J100, _ = load_J(f"{d}/lens_n100.pt")
        g100 = grams(WS, J100)
        res[name] = {"n_layers": n_layers}
        for _, _, na, nb in comps:
            Jb, _ = load_J(f"{d}/lens_n{nb}.pt")
            Jd = disjoint(J100, na, Jb, nb)
            gd = grams(WS, Jd)
            res[name][f"cka_n1-100_vs_n{na + 1}-{nb}"] = {l: cka(g100[l], gd[l]) for l in g100}
            res[name][f"cka_n1-100_vs_n{nb}"] = {l: cka(g100[l], grams(WS, {l: Jb[l]})[l]) for l in g100}
            del Jb, Jd, gd
        print(name, {k: round(sum(v.values()) / len(v), 4) for k, v in res[name].items() if k != "n_layers"}, flush=True)
    # effect-size reference: 1.7B-Base vs 1.7B at equal n=100 (same prompts)
    Jb, _ = load_J("lenses/ours/qwen3-1.7b-base/lens_n100.pt")
    Jd, _ = load_J("lenses/ours/qwen3-1.7b/lens_n100.pt")
    gb, gd = grams(WS_cache["qwen3-1.7b-base"], Jb), grams(WS_cache["qwen3-1.7b"], Jd)
    res["base_vs_distilled_1.7b_n100"] = {l: cka(gb[l], gd[l]) for l in gb}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    for k, v in res.items():
        for kk, vv in (v.items() if isinstance(v, dict) else []):
            if isinstance(vv, dict):
                print(k, kk, " ".join(f"{float(x):.3f}" for x in vv.values()))
    print("base_vs_distilled_1.7b_n100", " ".join(f"{x:.3f}" for x in res["base_vs_distilled_1.7b_n100"].values()))


if __name__ == "__main__":
    main()
