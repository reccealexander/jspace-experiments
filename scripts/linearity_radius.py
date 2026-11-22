"""Phase 1c: linearity radius of the model's response to J-space perturbations.

For a residual h = h_l[t] (layer l, position t) with norm s, perturb
h <- h + eps * s * v for unit directions v and eps on a log grid, and compare the
true change in the final-position logits with its local Taylor predictions:

    first order   z(0) + eps * g1
    second order  z(0) + eps * g1 + eps^2 / 2 * g2

g1 = dz/d(eps) and g2 = d2z/d(eps)^2 at eps = 0 are full-vocabulary derivatives.
g1 is exact (double-vjp trick; reverse mode only). g2 is a central difference of
exact first derivatives at +-delta, so rounding noise is divided by delta, not
delta^2. It is checked against exact reverse-over-reverse on the top logit for
every configuration.

The radius eps*_k is the smallest grid eps at which the order-k relative error
||dz - dz_k|| / ||dz|| reaches a tolerance (0.1 and 0.01; inf if never on the grid). Logits are mean-centered
first, because softmax ignores a shared shift.

Also: how far the lens's averaged Jacobian J_bar is from the local Jacobian
along v (lens predicts the sum over positions t' >= t of the final-residual
change).

Directions v at each (prompt, position, layer):
  active    unit J-lens vector of the top word-like lens token at (l, t)
  inactive  unit J-lens vector of a random word-like token ranked 5k-50k there
  random    isotropic random unit vector
  logit     unit logit-lens direction (g * W_U row) of the active token
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import jlens
import torch
import transformers
from jlens.examples import load_wikitext_prompts
from jlens.hooks import ActivationRecorder
from jlens.vis import _meaningful_token_mask

import jspace

EPS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 4.0]
DEPTHS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DIRECTIONS = ["active", "inactive", "random", "logit"]
TOLS = (0.1, 0.01)
DELTA = 2e-3


def load(model_name, lens_path):
    # device_map="cuda" materializes weights directly on the GPU; building on CPU and
    # then calling .cuda() needs 2x the fp32 model in the Spark's shared memory
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float32, attn_implementation="eager", device_map="cuda")
    tok = transformers.AutoTokenizer.from_pretrained(model_name)
    return tok, jlens.from_hf(hf, tok), jlens.JacobianLens.load(lens_path)


def build_prompts(n_probe, n_wiki):
    with open("external/jacobian-lens/data/experiments/probe-swap.json") as f:
        items = json.load(f)["items"]
    prompts = [it["prompt"].rstrip() for it in items[:n_probe]]
    prompts += [t[:300] for t in load_wikitext_prompts(1000 + n_wiki)[1000:]]
    return prompts


class Probe:
    """Forward passes with ``h_l[t] += a * s * v`` (``a`` batched or a scalar
    tensor that may require grad). Returns last-position logits and the final
    block's residuals at positions >= t."""

    def __init__(self, model, ids, layer, pos, s, v):
        self.model, self.ids, self.layer, self.pos = model, ids, layer, pos
        self.sv = s * v
        self.final = model.n_layers - 1
        self.onehot = torch.zeros(ids.shape[1], device=v.device)
        self.onehot[pos] = 1.0

    def __call__(self, a):
        a = a.reshape(-1)
        deltas = a[:, None] * self.sv[None, :]  # [B, d]

        def edit(_, h):
            return h + self.onehot[None, :, None] * deltas[:, None, :].to(h.dtype)

        batch = self.ids.expand(len(a), -1)
        with jspace.residual_edits(self.model, {self.layer: edit}), \
                ActivationRecorder(self.model.layers, at=[self.final]) as rec:
            self.model.forward(batch)
        H = rec.activations[self.final]  # [B, T, d]
        z = self.model.unembed(H[:, -1]).float()
        return z, H[:, self.pos:].float()

    def jvp(self, a0: float):
        """Exact (dz/da, dH/da) at a = a0 via the double-vjp trick."""
        a = torch.tensor([a0], device=self.sv.device, requires_grad=True)
        with torch.enable_grad():
            z, H = self(a)
            u1 = torch.zeros_like(z[0], requires_grad=True)
            u2 = torch.zeros_like(H[0], requires_grad=True)
            L = (z[0] * u1).sum() + (H[0] * u2).sum()
            (d1,) = torch.autograd.grad(L, a, create_graph=True)
            gz, gH = torch.autograd.grad(d1.sum(), [u1, u2])
        return gz, gH

    def second_exact(self, k: int) -> float:
        """Exact d2 z_k / da2 at 0 (reverse-over-reverse), for validation."""
        a = torch.zeros(1, device=self.sv.device, requires_grad=True)
        with torch.enable_grad():
            z, _ = self(a)
            (d1,) = torch.autograd.grad(z[0, k], a, create_graph=True)
            (d2,) = torch.autograd.grad(d1.sum(), a)
        return d2.item()


def centered(z):
    return z - z.mean(-1, keepdim=True)


def rel_err(true, pred):
    return ((centered(true) - centered(pred)).norm(dim=-1) / centered(true).norm(dim=-1).clamp_min(1e-12))


def kl(p_logits, q_logits):
    lp, lq = p_logits.log_softmax(-1), q_logits.log_softmax(-1)
    return (lp.exp() * (lp - lq)).sum(-1)


def radius(errs, tol):
    for e, r in zip(EPS, errs, strict=True):
        if r >= tol:
            return e
    return float("inf")


@torch.no_grad()
def run_config(model, lv, J_bar, ids, layer, pos, v, s):
    probe = Probe(model, ids, layer, pos, s, v)
    eps = torch.tensor([0.0] + EPS, device=v.device)
    z_all, _ = probe(eps)
    z0, z_eps = z_all[0], z_all[1:]
    dz = z_eps - z0
    g1, gH = probe.jvp(0.0)
    gp, _ = probe.jvp(DELTA)
    gm, _ = probe.jvp(-DELTA)
    g2 = (gp - gm) / (2 * DELTA)
    k = int(z0.argmax())
    g2_exact = probe.second_exact(k)
    e = eps[1:, None]
    pred1 = z0 + e * g1
    pred2 = pred1 + 0.5 * e ** 2 * g2
    r1 = rel_err(z_eps, pred1).tolist()
    r2 = rel_err(z_eps, pred2).tolist()
    # lens vs local Jacobian along v, in the final-residual basis (per unit eps)
    lens_pred = s * (J_bar @ v)
    local_sum = gH.sum(0)
    local_self = gH[0]
    cos = torch.nn.functional.cosine_similarity
    return {
        "r1": r1, "r2": r2,
        "kl1": kl(z_eps, pred1).tolist(), "kl2": kl(z_eps, pred2).tolist(),
        "top1_1": (pred1.argmax(-1) == z_eps.argmax(-1)).int().tolist(),
        "top1_2": (pred2.argmax(-1) == z_eps.argmax(-1)).int().tolist(),
        "top1_changed": (z_eps.argmax(-1) != z0.argmax()).int().tolist(),
        "dz_norm": centered(dz).norm(dim=-1).tolist(),
        "radius1": radius(r1, TOLS[0]), "radius2": radius(r2, TOLS[0]),
        "radius1_01": radius(r1, TOLS[1]), "radius2_01": radius(r2, TOLS[1]),
        "g1_norm": centered(g1).norm().item(), "g2_norm": centered(g2).norm().item(),
        "g2_check_relerr": abs(g2[k].item() - g2_exact) / max(abs(g2_exact), 1e-6),
        "g2_check_abs": [g2[k].item(), g2_exact],
        "lens_cos_sum": cos(lens_pred, local_sum, dim=0).item(),
        "lens_cos_self": cos(lens_pred, local_self, dim=0).item(),
        "lens_norm_ratio_sum": (lens_pred.norm() / local_sum.norm()).item(),
    }


def choose_directions(lv, layer, h, word_mask, rng, gen):
    scores = lv.scores(layer, h[None])[0].masked_fill(~word_mask, float("-inf"))
    order = scores.argsort(descending=True)
    active = int(order[0])
    inactive = int(order[rng.randrange(5000, 50000)])
    rand = torch.randn(h.shape[-1], device=h.device, generator=gen)
    w = lv.W_eff[active]
    return {
        "active": (lv.vectors(layer, [active])[0], active),
        "inactive": (lv.vectors(layer, [inactive])[0], inactive),
        "random": (rand / rand.norm(), None),
        "logit": (w / w.norm(), active),
    }


def summarize(rows, model):
    print(f"\n{'depth':>5} {'dir':>8} | {'n':>3} | {'rad1':>5} {'rad2':>5} {'rad1%':>5} {'rad2%':>5} | "
          f"{'r1@.1':>6} {'r2@.1':>6} {'r1@1':>6} {'r2@1':>6} | {'chg@.1':>6} {'chg@1':>6} | "
          f"{'cosJ':>5} | {'mass':>4} | {'g2chk':>7}")
    i1, i10 = EPS.index(0.1), EPS.index(1.0)

    def med(x):
        x = sorted(x)
        return x[len(x) // 2] if x else float("nan")

    for d in DEPTHS:
        for kind in DIRECTIONS:
            rs = [r for r in rows if r["depth_target"] == d and r["direction"] == kind]
            if not rs:
                continue
            print(f"{d:>5.1f} {kind:>8} | {len(rs):>3} | {med([r['radius1'] for r in rs]):>5.2f} "
                  f"{med([r['radius2'] for r in rs]):>5.2f} {med([r['radius1_01'] for r in rs]):>5.2f} "
                  f"{med([r['radius2_01'] for r in rs]):>5.2f} | "
                  f"{med([r['r1'][i1] for r in rs]):>6.3f} {med([r['r2'][i1] for r in rs]):>6.3f} "
                  f"{med([r['r1'][i10] for r in rs]):>6.3f} {med([r['r2'][i10] for r in rs]):>6.3f} | "
                  f"{sum(r['top1_changed'][i1] for r in rs) / len(rs):>6.2f} "
                  f"{sum(r['top1_changed'][i10] for r in rs) / len(rs):>6.2f} | "
                  f"{med([r['lens_cos_sum'] for r in rs]):>5.2f} | {med([r['massive_share'] for r in rs]):>4.2f} | "
                  f"{med([r['g2_check_relerr'] for r in rs]):>7.1e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--lens", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n_probe", type=int, default=16)
    parser.add_argument("--n_wiki", type=int, default=8)
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    tok, model, lens = load(args.model, args.lens)
    lv = jspace.LensVectors(model, lens)
    word_mask = _meaningful_token_mask(tok, lv.W_eff.shape[0], lv.W_eff.device)
    layers = sorted({min(lens.source_layers, key=lambda l: abs(l / (model.n_layers - 1) - d)) for d in DEPTHS})
    depth_of = {l: min(DEPTHS, key=lambda d: abs(l / (model.n_layers - 1) - d)) for l in layers}
    prompts = build_prompts(args.n_probe, args.n_wiki)
    rng, gen = random.Random(0), torch.Generator(device="cuda").manual_seed(0)
    rows = []
    start = time.perf_counter()
    for pi, prompt in enumerate(prompts):
        ids = model.encode(prompt, max_length=64)
        T = ids.shape[1]
        res = jspace.residuals(model, ids, layers)
        for pos in sorted({T - 1, max(2, T // 2)}):
            for layer in layers:
                h = res[layer][pos]
                s = h.norm().item()
                # share of the norm in the 3 largest-magnitude (massive-activation) dims
                top3 = h.abs().topk(3).values
                massive_share = (top3.norm() / h.norm()).item()
                dirs = choose_directions(lv, layer, h, word_mask, rng, gen)
                for kind, (v, token) in dirs.items():
                    row = run_config(model, lv, lv.J(layer), ids, layer, pos, v.float(), s)
                    row.update({"prompt_idx": pi, "pos": pos, "last": pos == T - 1, "layer": layer,
                                "depth": layer / (model.n_layers - 1), "depth_target": depth_of[layer],
                                "direction": kind, "token": token,
                                "token_str": tok.decode([token]) if token is not None else None,
                                "resid_norm": s, "massive_share": massive_share})
                    rows.append(row)
        print(f"prompt {pi + 1}/{len(prompts)} done, {len(rows)} configs, {time.perf_counter() - start:.0f}s",
              flush=True)
    with open(args.out, "w") as f:
        json.dump({"model": args.model, "lens": args.lens, "eps": EPS, "tols": TOLS, "delta": DELTA,
                   "rows": rows}, f)
    summarize(rows, model)


if __name__ == "__main__":
    main()
