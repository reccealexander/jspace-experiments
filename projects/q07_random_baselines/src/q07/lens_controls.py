"""J-lens random-model controls.

Fits: a J-lens on Qwen3 whose decoder blocks are re-initialised (N(0, 0.02), norms = 1) or
shuffled (entries of every block tensor permuted), embedding / final norm / tied unembedding
kept (scope=blocks), with jlens's own estimator and conventions (max_seq_len 128, skip 16,
final-block target), on the same WikiText prompts as lenses/ours/qwen3-0.6b.

Evaluation lenses, all applied to the *trained* model:
  trained   (lenses/ours/...), reinit / shuffle (fitted above), identity (logit lens),
  rotated   (Q J_trained with a seeded random orthogonal Q: same spectrum, output alignment lost)
Metrics:
  readout   KL(model || lens) and top-1 agreement with the model's own next-token prediction,
            per layer, on held-out token rows
  evals     pass@k on the jlens lens-eval sets (min over layers <= 90% depth), via the helpers of
            scripts/compare_lenses.py
  perturb   patching faithfulness: add delta (||delta|| = eps ||h||, random direction) at layer l,
            position p; cosine of J_l delta with the actual change of the final-block residual,
            summed over positions >= p (the estimator's semantics) and at p alone
  own_model each lens on its own (random) model: KL(own model || lens) for J vs identity, i.e.
            how much of the J-lens's advantage over the logit lens is architectural
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os

import torch

from q07.model import randomize_model


def weights_fingerprint(model, n=8):
    h = hashlib.sha1()
    named = list(model.named_parameters())
    for i, (name, p) in enumerate(named):
        if i % max(1, len(named) // n) == 0:
            h.update(name.encode())
            h.update(p.detach().float().flatten()[:64].cpu().numpy().tobytes())
    return h.hexdigest()


def random_model(name, mode, seed, *, scope="blocks", device="cuda", dtype=torch.bfloat16):
    from q07.model import load_model
    model = load_model(name, dtype=dtype, device=device)
    if mode != "none":
        randomize_model(model, mode=mode, seed=seed, scope=scope)
    return model


def fit_random_lens(model, tokenizer, prompts, out_dir, *, n_prompts, dim_batch=128, max_seq_len=128,
                    compile=True, checkpoint_every=10):
    import jlens
    from jlens.fitting import fit
    os.makedirs(out_dir, exist_ok=True)
    fp_path = os.path.join(out_dir, "weights_fingerprint.json")
    fp = weights_fingerprint(model)
    if os.path.exists(fp_path):
        old = json.load(open(fp_path))["fingerprint"]
        if old != fp:
            raise RuntimeError(f"{out_dir}: model weights differ from the checkpointed fit")
    else:
        json.dump({"fingerprint": fp}, open(fp_path, "w"))
    lm = jlens.from_hf(model, tokenizer, compile=compile)
    lens = fit(lm, prompts[:n_prompts], dim_batch=dim_batch, max_seq_len=max_seq_len,
               checkpoint_path=os.path.join(out_dir, "fit_ckpt.pt"), checkpoint_every=checkpoint_every)
    lens.save(os.path.join(out_dir, "lens.pt"))
    return lens


def rotated_lens(J: dict, seed=0):
    gen = torch.Generator().manual_seed(seed)
    d = next(iter(J.values())).shape[0]
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen, dtype=torch.float64))
    Q = Q.float()
    return {l: Q @ M.float() for l, M in J.items()}


def _compare_lenses_module(root="."):
    path = os.path.join(root, "scripts", "compare_lenses.py")
    spec = importlib.util.spec_from_file_location("compare_lenses_q07", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stack(J, layers, device):
    return None if J is None else torch.stack([J[l].float() for l in layers]).to(device)


@torch.no_grad()
def readout_metrics(lm, Js: dict, layers, token_rows, *, skip=16):
    """KL(model final || lens) and top-1 agreement per layer, over positions skip..T-2."""
    from jlens.hooks import ActivationRecorder
    dev = lm.input_device
    final = lm.n_layers - 1
    sums = {n: torch.zeros(2, len(layers), device=dev) for n in Js}
    n_pos = 0
    stacked = {n: _stack(J, layers, dev) for n, J in Js.items()}
    for ids in token_rows:
        ids = ids[None].to(dev)
        with ActivationRecorder(lm.layers, at=sorted(set(layers) | {final})) as rec:
            lm.forward(ids)
            res = {l: rec.activations[l][0, skip:-1].float() for l in set(layers) | {final}}
        ref = lm.unembed(res[final]).float().log_softmax(-1)
        top1 = ref.argmax(-1)
        n_pos += ref.shape[0]
        for i, l in enumerate(layers):
            h = res[l]
            for n, J in stacked.items():
                x = h if J is None else h @ J[i].T
                lp = lm.unembed(x).float().log_softmax(-1)
                sums[n][0, i] += (ref.exp() * (ref - lp)).sum()
                sums[n][1, i] += (lp.argmax(-1) == top1).sum()
    return {n: {"kl": (s[0] / n_pos).tolist(), "top1": (s[1] / n_pos).tolist()} for n, s in sums.items()} | {
        "layers": layers, "n_positions": n_pos}


@torch.no_grad()
def eval_pass_at_k(lm, tok, Js: dict, layers, *, root=".", eval_sets=None, gloss=None):
    cl = _compare_lenses_module(root)
    dev = lm.input_device
    eval_sets = eval_sets or cl.EVAL_SETS
    band = [i for i, l in enumerate(layers) if l / (lm.n_layers - 1) <= 0.9]
    stacked = {n: _stack(J, layers, dev) for n, J in Js.items()}
    gindex = cl.load_gloss_index(gloss) if gloss else None
    out = {}
    for es in eval_sets:
        items = json.load(open(os.path.join(root, cl.EVAL_DIR, f"lens-eval-{es}.json")))["items"]
        hits = {n: {k: 0.0 for k in cl.KS} for n in Js}
        n_items = 0
        for item in items:
            targets = []
            for w in item["intermediates"]:
                forms = cl.synonyms(w, es)
                ids_ = set(cl.single_token_ids(tok, forms))
                if gindex is not None:
                    ids_ |= cl.gloss_ids(gindex, forms)
                if ids_:
                    targets.append(sorted(ids_))
            if not targets:
                continue
            ids = lm.encode(item["prompt"])
            pos = cl.readout_position(es, ids, tok)
            res = cl.residuals(lm, ids, layers)[:, pos]
            n_items += 1
            for n, J in stacked.items():
                logits = cl.lens_logits(lm, J, res)
                ranks = torch.stack([(logits > logits[:, t].max(-1, keepdim=True).values).sum(-1) + 1 for t in targets])
                best = ranks[:, band].min(-1).values.tolist()
                for k in cl.KS:
                    hits[n][k] += sum(r <= k for r in best) / len(best)
        out[es] = {"n_items": n_items, "pass_at_k_band": {n: {k: v / max(n_items, 1) for k, v in h.items()} for n, h in hits.items()}}
    return out


@torch.no_grad()
def perturb_faithfulness(hf_model, Js: dict, layers, token_rows, *, eps=0.1, n_dirs=16, skip=16, seed=0):
    """Mean cosine between J_l delta and the actual final-block residual change (sum over
    positions >= p, and at p), for random directions at a random valid position per row."""
    gen = torch.Generator().manual_seed(seed)
    blocks = hf_model.model.layers
    final = len(blocks) - 1
    dev = next(hf_model.parameters()).device
    acc = {n: {"cos_sum": [0.0] * len(layers), "cos_same": [0.0] * len(layers)} for n in Js}
    count = 0
    for ids in token_rows:
        T = ids.shape[0]
        p = int(torch.randint(skip, T - 1, (1,), generator=gen))
        ids_b = ids[None].expand(n_dirs, -1).to(dev)
        cap = {}
        hf = blocks[final].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o if torch.is_tensor(o) else o[0]))
        try:
            hf_model.model(input_ids=ids[None].to(dev), use_cache=False)
            base = cap["h"][0].float()
            for i, l in enumerate(layers):
                hl = {}
                h1 = blocks[l].register_forward_hook(lambda m, inp, o: hl.__setitem__("h", o if torch.is_tensor(o) else o[0]))
                hf_model.model(input_ids=ids[None].to(dev), use_cache=False)
                h1.remove()
                hnorm = hl["h"][0, p].float().norm()
                dirs = torch.randn(n_dirs, base.shape[-1], generator=gen).to(dev)
                dirs = dirs / dirs.norm(dim=-1, keepdim=True) * eps * hnorm
                delta = torch.zeros(n_dirs, T, base.shape[-1], device=dev)
                delta[:, p] = dirs

                def add(m, inp, o, delta=delta):
                    t = o if torch.is_tensor(o) else o[0]
                    t = t + delta.to(t.dtype)
                    return t if torch.is_tensor(o) else (t,) + tuple(o[1:])
                h2 = blocks[l].register_forward_hook(add)
                hf_model.model(input_ids=ids_b, use_cache=False)
                h2.remove()
                dh = cap["h"].float() - base[None]
                tgt_sum = dh[:, p:T - 1].sum(1)  # valid targets are p..T-2, as in the estimator
                tgt_same = dh[:, p]
                for n, J in Js.items():
                    pred = dirs if J is None else dirs @ J[l].float().to(dev).T
                    acc[n]["cos_sum"][i] += torch.nn.functional.cosine_similarity(pred, tgt_sum, -1).mean().item()
                    acc[n]["cos_same"][i] += torch.nn.functional.cosine_similarity(pred, tgt_same, -1).mean().item()
        finally:
            hf.remove()
        count += 1
    return {n: {k: [v / count for v in vs] for k, vs in a.items()} for n, a in acc.items()} | {"layers": layers, "eps": eps}
