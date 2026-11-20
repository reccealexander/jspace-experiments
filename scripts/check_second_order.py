"""Phase 0.7: check that second-order derivatives through the model agree across
methods before building Phase 1 on them.

Scalar target: the final-position logit of token ``w`` after perturbing the
layer-``l`` residual at position ``t`` by ``a*u + b*v`` (``u``, ``v`` unit
directions scaled by the layer's residual norm at ``t``). Compares, at a=b=0:

  first order  d f/da     : reverse-mode grad, forward-mode jvp, central FD
  second order d2f/da db  : reverse-over-reverse, forward-over-forward (torch.func),
                            central FD over an epsilon sweep, fp64 FD reference
"""

import argparse
import time
from contextlib import nullcontext

import jlens
import torch
import transformers
from torch.func import jvp
from torch.nn.attention import SDPBackend, sdpa_kernel

import jspace

PROMPT = "Fact: The currency used in the country shaped like a boot is"


def build(model_name, dtype, attn):
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        model_name, dtype=dtype, attn_implementation=attn
    ).cuda()
    tok = transformers.AutoTokenizer.from_pretrained(model_name)
    return hf, tok, jlens.from_hf(hf, tok)


def make_f(model, ids, layer, pos, u, v, token):
    final = model.n_layers - 1

    def f(a, b):
        def edit(_, h):
            delta = torch.zeros_like(h)
            delta[:, pos] = (a * u + b * v).to(h.dtype)
            return h + delta

        with jspace.residual_edits(model, {layer: edit}), \
                jlens.hooks.ActivationRecorder(model.layers, at=[final]) as rec:
            model.forward(ids)
        return model.unembed(rec.activations[final][0, -1])[token].to(torch.float64)

    return f


def directions(model, ids, layer, pos, lv, tok, dtype):
    """u = J-lens vector of ' Italy', v = J-lens vector of ' euro', each scaled to
    the residual norm at (layer, pos)."""
    h = jspace.residuals(model, ids, [layer])[layer][pos]
    scale = h.norm()
    u = lv.vectors(layer, [jspace.primary_token(tok, "Italy")])[0] * scale
    v = lv.vectors(layer, [jspace.primary_token(tok, "euro")])[0] * scale
    return u.to(dtype), v.to(dtype)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--lens", required=True)
    parser.add_argument("--layer_frac", type=float, default=0.5)
    args = parser.parse_args()

    results = {}
    configs = [(torch.float32, "eager", None), (torch.float32, "sdpa", None),
               (torch.float32, "sdpa", SDPBackend.MATH), (torch.float64, "eager", None)]
    for dtype, attn, backend in configs:
        with sdpa_kernel(backend) if backend is not None else nullcontext():
            run_config(args, results, dtype, attn, backend)
    report(results)


def run_config(args, results, dtype, attn, backend):
    if True:
        hf, tok, model = build(args.model, dtype, attn)
        lens = jlens.JacobianLens.load(args.lens)
        lv = jspace.LensVectors(model, lens)
        ids = model.encode(PROMPT)
        layer = round(args.layer_frac * (model.n_layers - 1))
        pos = ids.shape[1] - 2  # ' boot'
        token = jspace.primary_token(tok, "euro")
        u, v = directions(model, ids, layer, pos, lv, tok, dtype)
        f = make_f(model, ids, layer, pos, u, v, token)
        z = torch.zeros((), device="cuda", dtype=dtype)
        one = torch.ones((), device="cuda", dtype=dtype)
        name = f"{str(dtype).split('.')[-1]}/{attn}" + ("-math" if backend is not None else "")
        r = {}

        # first order
        a = z.clone().requires_grad_(True)
        b = z.clone().requires_grad_(True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = f(a, b)
        ga, = torch.autograd.grad(out, a, create_graph=True)
        r["d1_reverse"] = ga.item()
        # second order, reverse-over-reverse
        try:
            gab, = torch.autograd.grad(ga, b)
            torch.cuda.synchronize()
            r["d2_rev_rev"] = gab.item()
            r["t_rev_rev_s"] = time.perf_counter() - t0
        except RuntimeError as exc:
            r["rev_rev_error"] = f"{type(exc).__name__}: {exc}"[:300]

        with torch.no_grad():
            try:
                t0 = time.perf_counter()
                _, d1 = jvp(lambda a_: f(a_, z), (z,), (one,))  # noqa: B023 (called immediately)
                r["d1_forward"] = d1.item()
                _, d2 = jvp(lambda b_: jvp(lambda a_: f(a_, b_), (z,), (one,))[1], (z,), (one,))  # noqa: B023
                torch.cuda.synchronize()
                r["d2_fwd_fwd"] = d2.item()
                r["t_fwd_fwd_s"] = time.perf_counter() - t0
            except Exception as exc:  # forward-mode AD support varies by kernel
                r["fwd_error"] = f"{type(exc).__name__}: {exc}"[:300]

            for eps in [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4]:
                e = torch.tensor(eps, device="cuda", dtype=dtype)
                r[f"d1_fd_{eps:g}"] = ((f(e, z) - f(-e, z)) / (2 * eps)).item()
                r[f"d2_fd_{eps:g}"] = ((f(e, e) - f(e, -e) - f(-e, e) + f(-e, -e)) / (4 * eps * eps)).item()
        results[name] = r
        print(f"\n== {name}  layer {layer}/{model.n_layers - 1}, pos {pos} ({tok.decode([ids[0, pos]])!r})")
        for k, val in r.items():
            print(f"  {k:>14}: {val}")
        del hf, model, lv
        torch.cuda.empty_cache()


def report(results):
    ref = results["float64/eager"]
    print("\nrelative error vs float64/eager reverse-over-reverse "
          f"(d2 = {ref['d2_rev_rev']:.6g}, d1 = {ref['d1_reverse']:.6g})")
    for name, r in results.items():
        for k in ["d2_rev_rev", "d2_fwd_fwd", "d2_fd_0.01", "d2_fd_0.001", "d1_reverse", "d1_forward"]:
            if k in r:
                base = ref["d2_rev_rev"] if k.startswith("d2") else ref["d1_reverse"]
                print(f"  {name:>14} {k:>12}: {abs(r[k] - base) / abs(base):.2e}")


if __name__ == "__main__":
    main()
