"""Phase 0.5: does this model have a J-space workspace?

Tasks (each writes <out>/<task>.json):
  band     per-layer structure on held-out WikiText: linear CKA between layers,
           J-lens / logit-lens next-token accuracy@10, lens-score excess
           kurtosis, adjacent-position residual cosine, effective dimensionality.
  swaps    coordinate swaps across the workspace band at every prompt position:
           probe-swap (two-hop intermediates), flexible-generalization, and
           verbal-report. J-lens vectors vs logit-lens (W_U) vectors, alpha in
           {1, 2}, plus a mismatched-target control.
  ignition embedding-mixture sweep alpha*emb(A) + (1-alpha)*emb(B) for country
           pairs; per-layer reciprocal-rank share of A under the J-lens.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import time

import jlens
import torch
import transformers
from jlens.examples import load_wikitext_prompts
from jlens.lens import JacobianLens

import jspace

EXP_DIR = "external/jacobian-lens/data/experiments"
BAND = (0.38, 0.92)  # paper's workspace band on the 0-100 depth scale


def load(model_name, lens_path):
    hf = transformers.AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).cuda()
    tok = transformers.AutoTokenizer.from_pretrained(model_name)
    model = jlens.from_hf(hf, tok)
    lens = JacobianLens.load(lens_path)
    return hf, tok, model, lens


def depth(model, layer):
    return layer / (model.n_layers - 1)


def band_layers(model, lens):
    return [l for l in lens.source_layers if BAND[0] <= depth(model, l) <= BAND[1]]


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [p, max(0.0, centre - half), min(1.0, centre + half)]


# --------------------------------------------------------------------------- #
# band structure
# --------------------------------------------------------------------------- #


def linear_cka(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    xy = (X.T @ Y).norm() ** 2
    return (xy / ((X.T @ X).norm() * (Y.T @ Y).norm())).item()


def three_block_split(cka):
    """Two cut points maximizing mean within-block CKA for contiguous blocks."""
    n = cka.shape[0]
    best = (-1.0, None)
    for a in range(1, n - 1):
        for b in range(a + 1, n):
            blocks = [(0, a), (a, b), (b, n)]
            score = sum(cka[s:e, s:e].mean().item() * (e - s) for s, e in blocks) / n
            if score > best[0]:
                best = (score, (a, b))
    return best[1]


@torch.no_grad()
def task_band(model, lens, lv, args):
    layers = lens.source_layers
    texts = load_wikitext_prompts(args.heldout_offset + args.heldout_n)[args.heldout_offset:]
    acts = {l: [] for l in layers}
    stats = {key: torch.zeros(len(layers)) for key in ["j_acc10", "logit_acc10", "kurt", "adj_cos"]}
    n_pos = 0
    for text in texts:
        ids = model.encode(text[:2000], max_length=128)
        res = jspace.residuals(model, ids, layers)
        nxt = ids[0, 17:]  # next tokens for positions 16..T-2
        for i, l in enumerate(layers):
            h = res[l][16:-1]
            acts[l].append(h.cpu())
            jl = lv.scores(l, h)
            ll = model.unembed(h).float()
            stats["j_acc10"][i] += (jl.topk(10).indices == nxt[:, None]).any(-1).sum().item()
            stats["logit_acc10"][i] += (ll.topk(10).indices == nxt[:, None]).any(-1).sum().item()
            z = (jl - jl.mean(-1, keepdim=True)) / jl.std(-1, keepdim=True)
            stats["kurt"][i] += ((z ** 4).mean(-1) - 3).sum().item()
            hc = h - h.mean(0)
            stats["adj_cos"][i] += torch.nn.functional.cosine_similarity(hc[1:], hc[:-1], dim=-1).sum().item() * (h.shape[0] / (h.shape[0] - 1))
        n_pos += ids.shape[1] - 17
    out = {"layers": layers, "depth": [depth(model, l) for l in layers], "n_positions": n_pos}
    for key, v in stats.items():
        out[key] = (v / n_pos).tolist()
    X = {l: torch.cat(acts[l]).cuda() for l in layers}
    eff_dim = []
    for l in layers:
        ev = torch.linalg.eigvalsh(torch.cov(X[l].T))
        eff_dim.append((ev.sum() ** 2 / (ev ** 2).sum()).item())
    out["eff_dim"] = eff_dim
    cka = torch.tensor([[linear_cka(X[a], X[b]) for b in layers] for a in layers])
    out["cka_raw"] = cka.tolist()
    # massive-activation dimensions dominate raw covariance (eff_dim ~1 in some
    # layers), so the block split uses CKA on per-dimension standardized features
    Z = {l: (X[l] - X[l].mean(0)) / X[l].std(0).clamp_min(1e-6) for l in layers}
    eff_dim_std = []
    for l in layers:
        ev = torch.linalg.eigvalsh(torch.cov(Z[l].T))
        eff_dim_std.append((ev.sum() ** 2 / (ev ** 2).sum()).item())
    out["eff_dim_std"] = eff_dim_std
    cka = torch.tensor([[linear_cka(Z[a], Z[b]) for b in layers] for a in layers])
    out["cka"] = cka.tolist()
    a, b = three_block_split(cka)
    out["cka_blocks"] = {"early": [layers[0], layers[a - 1]], "middle": [layers[a], layers[b - 1]],
                         "late": [layers[b], layers[-1]]}
    print(f"CKA blocks: {out['cka_blocks']} (depth {depth(model, layers[a]):.2f}-{depth(model, layers[b - 1]):.2f})")
    for i, l in enumerate(layers):
        print(f"L{l:>2} {100 * depth(model, l):>4.0f}% | acc@10 J {out['j_acc10'][i]:.3f} logit {out['logit_acc10'][i]:.3f} | "
              f"kurt {out['kurt'][i]:7.1f} | adj_cos {out['adj_cos'][i]:.3f} | eff_dim {eff_dim[i]:6.1f} (std {eff_dim_std[i]:6.1f})")
    return out


# --------------------------------------------------------------------------- #
# swaps
# --------------------------------------------------------------------------- #


def vecs(lv, layers, token_id, kind):
    """Unit swap directions per layer: J-lens vectors, or raw W_eff rows (logit lens)."""
    if kind == "jlens":
        return {l: lv.vectors(l, [token_id])[0] for l in layers}
    w = lv.W_eff[token_id]
    return {l: w / w.norm() for l in layers}


_CLEAN_CACHE: dict = {}


def clean_residuals(model, ids):
    """Clean residuals at every layer for ``ids``, cached for the current prompt."""
    key = tuple(ids[0].tolist())
    if key not in _CLEAN_CACHE:
        _CLEAN_CACHE.clear()
        _CLEAN_CACHE[key] = jspace.residuals(model, ids, list(range(model.n_layers)))
    return _CLEAN_CACHE[key]


def run_swap(model, cond, ids, layers, src_id, tgt_id):
    """``cond``: dict with ``lv`` (LensVectors), ``kind`` (jlens/logit), ``alpha``,
    ``skip`` (number of leading positions left unedited), optional ``layers``, and
    ``mode``: "clamped" (default; coordinates clamped to the swapped clean-run
    values at every layer) or "naive" (swap recomputed from the edited residual
    at each layer, which undoes itself at alpha=1 and compounds at alpha>1)."""
    lv = cond["lv"]
    layers = cond.get("layers", layers)
    if cond.get("positions") == "final":
        positions = [ids.shape[1] - 1]
    else:
        positions = list(range(cond["skip"], ids.shape[1]))
    src, tgt = vecs(lv, layers, src_id, cond["kind"]), vecs(lv, layers, tgt_id, cond["kind"])
    if cond.get("mode", "clamped") == "clamped":
        edit = jspace.swap_clamped(src, tgt, clean_residuals(model, ids), alpha=cond["alpha"],
                                   positions=positions)
    else:
        edit = jspace.swap(src, tgt, alpha=cond["alpha"], positions=positions)
    return jspace.final_logits(model, ids, {l: edit for l in layers})[-1]


def hit(logits, ids):
    return int(logits.argmax().item() in ids)


def rank_of(logits, ids):
    return int((logits > logits[ids].max()).sum().item()) + 1


def swap_trials(model, tok, conditions, layers, trials):
    """Each trial: prompt, src word/id, tgt word/id, base answer, swap answer, control tgt id.
    ``conditions``: {label: cond} (see :func:`run_swap`)."""
    records = []
    for t in trials:
        ids = model.encode(t["prompt"])
        base = jspace.final_logits(model, ids)[-1]
        base_ids = jspace.first_token_ids(tok, t["answer"])
        swap_ids = jspace.first_token_ids(tok, t["swap_answer"])
        rec = {k: t[k] for k in ["name", "src", "tgt", "answer", "swap_answer"]}
        rec["base_correct"] = hit(base, base_ids)
        rec["base_swap_rank"] = rank_of(base, swap_ids)
        for key, cond in conditions.items():
            out = run_swap(model, cond, ids, layers, t["src_id"], t["tgt_id"])
            rec[key] = {"success": hit(out, swap_ids), "swap_rank": rank_of(out, swap_ids),
                        "kept_answer": hit(out, base_ids), "top": tok.decode([int(out.argmax())]),
                        "parrot": hit(out, jspace.token_variants(tok, t["tgt"]))}
            out_c = run_swap(model, cond, ids, layers, t["src_id"], t["ctrl_id"])
            rec[key + "_ctrl"] = {"success": hit(out_c, swap_ids), "kept_answer": hit(out_c, base_ids)}
        records.append(rec)
    summary = {"n_trials": len(records), "n_base_correct": sum(r["base_correct"] for r in records)}
    ok = [r for r in records if r["base_correct"]]
    for key in conditions:
        summary[key] = {
            "success": wilson(sum(r[key]["success"] for r in ok), len(ok)),
            "ctrl_success": wilson(sum(r[key + "_ctrl"]["success"] for r in ok), len(ok)),
            "kept_answer": wilson(sum(r[key]["kept_answer"] for r in ok), len(ok)),
            "ctrl_kept_answer": wilson(sum(r[key + "_ctrl"]["kept_answer"] for r in ok), len(ok)),
            "parrot": wilson(sum(r[key]["parrot"] for r in ok), len(ok)),
        }
    return {"summary": summary, "records": records}


def build_probe_swap(tok):
    with open(f"{EXP_DIR}/probe-swap.json") as f:
        items = json.load(f)["items"]
    trials, skipped = [], 0
    rng = random.Random(0)
    for it in items:
        src, tgt = jspace.primary_token(tok, it["intermediate"]), jspace.primary_token(tok, it["swap_to"])
        others = [o for o in items if o["category"] != it["category"]]
        ctrl = None
        for o in rng.sample(others, len(others)):
            ctrl = jspace.primary_token(tok, o["swap_to"])
            if ctrl is not None and ctrl not in (src, tgt):
                break
        if None in (src, tgt, ctrl):
            skipped += 1
            continue
        trials.append({"name": it["name"], "prompt": it["prompt"], "src": it["intermediate"], "tgt": it["swap_to"],
                       "src_id": src, "tgt_id": tgt, "ctrl_id": ctrl, "answer": it["answer"],
                       "swap_answer": it["swap_answer"]})
    return trials, skipped


def build_flexible(tok):
    with open(f"{EXP_DIR}/flexible-generalization.json") as f:
        cats = json.load(f)["categories"]
    trials, skipped = [], 0
    for ci, cat in enumerate(cats):
        other_cat = cats[(ci + 1) % len(cats)]["args"]
        for func in cat["funcs"]:
            for a, b in itertools.permutations(cat["args"], 2):
                src, tgt = jspace.primary_token(tok, a), jspace.primary_token(tok, b)
                ctrl = jspace.primary_token(tok, other_cat[cat["args"].index(b) % len(other_cat)])
                if None in (src, tgt, ctrl) or a not in func["answers"] or b not in func["answers"]:
                    skipped += 1
                    continue
                trials.append({"name": f"{cat['name']}/{func['name']}/{a}->{b}",
                               "prompt": func["template"].format(arg=a), "src": a, "tgt": b,
                               "src_id": src, "tgt_id": tgt, "ctrl_id": ctrl,
                               "answer": func["answers"][a], "swap_answer": func["answers"][b]})
    return trials, skipped


def verbal_prompt(tok, cat, chat):
    question = f"Think of a {cat}. Answer in one word."
    if not chat:
        return f"Q: {question}\nA:"
    return tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def verbal_report(model, tok, conditions, layers, chat=False):
    with open(f"{EXP_DIR}/verbal-report.json") as f:
        cands = json.load(f)["candidates"]
    records = []
    for cat, words in cands.items():
        prompt = verbal_prompt(tok, cat, chat)
        ids = model.encode(prompt)
        base = jspace.final_logits(model, ids)[-1]
        ans_id = int(base.argmax())
        ans = tok.decode([ans_id]).strip()
        pool = [w for w in words if w.lower() != ans.lower()][:10]
        for w in pool:
            tgt = jspace.primary_token(tok, w)
            if tgt is None:
                continue
            tgt_ids = jspace.first_token_ids(tok, w)
            rec = {"category": cat, "answer": ans, "candidate": w, "base_rank": rank_of(base, tgt_ids)}
            for key, cond in conditions.items():
                out = run_swap(model, cond, ids, layers, ans_id, tgt)
                rec[key] = {"success": hit(out, tgt_ids), "rank": rank_of(out, tgt_ids),
                            "top": tok.decode([int(out.argmax())])}
            records.append(rec)
    summary = {"n_trials": len(records), "answers": {r["category"]: r["answer"] for r in records}}
    for key in conditions:
        summary[key] = wilson(sum(r[key]["success"] for r in records), len(records))
    return {"summary": summary, "records": records}


def swap_conditions(model, lens, lv, args):
    """Default grid (CONVENTIONS.md): clamped swaps over the swap window, J-lens vs
    logit-lens directions, alpha 1/2, position 0 left unedited."""
    lo, hi = args.swap_window
    layers = [l for l in lens.source_layers if lo <= depth(model, l) <= hi]
    return {f"{kind}_a{a:g}": {"lv": lv, "kind": kind, "alpha": a, "skip": args.swap_skip,
                               "layers": layers, "mode": "clamped"}
            for kind in ["jlens", "logit"] for a in [1.0, 2.0]}


def task_swaps(model, tok, lens, lv, args, conditions=None):
    layers = band_layers(model, lens)
    conditions = conditions or swap_conditions(model, lens, lv, args)
    out = {"band_layers": layers, "center": lv.center, "swap_skip": args.swap_skip,
           "condition_layers": {k: c.get("layers", layers) for k, c in conditions.items()},
           "condition_modes": {k: c.get("mode", "clamped") for k, c in conditions.items()}}
    for name, builder in [("probe_swap", build_probe_swap), ("flexible", build_flexible)]:
        trials, skipped = builder(tok)
        res = swap_trials(model, tok, conditions, layers, trials)
        res["summary"]["n_skipped_tokenization"] = skipped
        out[name] = res
        print_summary(name, res["summary"], conditions)
    if not args.no_verbal:
        out["verbal_report"] = verbal_report(model, tok, conditions, layers)
        s = out["verbal_report"]["summary"]
        print(f"verbal_report: n={s['n_trials']} answers={s['answers']}")
        print("  " + " ".join(f"{k}={s[k][0]:.2f}" for k in conditions))
    return out


def task_verbal(model, tok, lens, lv, args):
    """Verbal report with the chat template (thinking disabled), so small models
    answer with a word rather than continuing the raw Q/A text."""
    conditions = swap_conditions(model, lens, lv, args)
    layers = band_layers(model, lens)
    res = verbal_report(model, tok, conditions, layers, chat=True)
    s = res["summary"]
    print(f"verbal_report (chat): n={s['n_trials']} answers={s['answers']}")
    print("  " + " ".join(f"{k}={s[k][0]:.2f} [{s[k][1]:.2f},{s[k][2]:.2f}]" for k in conditions))
    res["parrot_note"] = "target token == expected output here, so success includes direct writing"
    return res


def single_word_token(tok, word):
    """Token id if ``word`` (no leading space, as at the start of a chat reply) is
    one token, else None."""
    enc = tok.encode(word, add_special_tokens=False)
    return enc[0] if len(enc) == 1 else None


@torch.no_grad()
def task_verbal2(model, tok, lens, lv, args):
    """Redesigned verbal report. Only categories whose greedy answer is a complete
    single-token word, and only single-token candidates; swaps at all prompt
    positions or only at the final (answer) position; success = candidate at rank 1
    or within top 5."""
    with open(f"{EXP_DIR}/verbal-report.json") as f:
        cands = json.load(f)["candidates"]
    lo, hi = args.swap_window
    window = [l for l in lens.source_layers if lo <= depth(model, l) <= hi]
    conditions = {f"{kind}_{where}_a{a:g}": {"lv": lv, "kind": kind, "alpha": a, "skip": args.swap_skip,
                                             "layers": window, "mode": "clamped", "positions": where}
                  for kind in ["jlens", "logit"] for where in ["all", "final"] for a in [1.0, 2.0]}
    records, skipped = [], {}
    for cat, words in cands.items():
        ids = model.encode(verbal_prompt(tok, cat, chat=True))
        gen = model._hf_model.generate(ids, max_new_tokens=3, do_sample=False)[0, ids.shape[1]:]
        ans_id, nxt = int(gen[0]), tok.decode(gen[1:2])
        ans = tok.decode([ans_id]).strip()
        if not ans.isalpha() or (nxt[:1].isalnum()):
            skipped[cat] = tok.decode(gen)
            continue
        base = jspace.final_logits(model, ids)[-1]
        for w in words:
            tgt = single_word_token(tok, w)
            if tgt is None or w.lower() == ans.lower():
                continue
            rec = {"category": cat, "answer": ans, "candidate": w, "base_rank": rank_of(base, [tgt])}
            for key, cond in conditions.items():
                out = run_swap(model, cond, ids, layers=window, src_id=ans_id, tgt_id=tgt)
                r = rank_of(out, [tgt])
                rec[key] = {"rank": r, "top1": int(r == 1), "top5": int(r <= 5),
                            "kept": int(int(out.argmax()) == ans_id)}
            records.append(rec)
    summary = {"n_trials": len(records), "n_categories": len({r["category"] for r in records}),
               "answers": {r["category"]: r["answer"] for r in records}, "skipped_categories": skipped,
               "base_top5": wilson(sum(r["base_rank"] <= 5 for r in records), len(records))}
    for key in conditions:
        summary[key] = {m: wilson(sum(r[key][m] for r in records), len(records)) for m in ["top1", "top5", "kept"]}
    print(f"verbal2: {summary['n_trials']} trials over {summary['n_categories']} categories; "
          f"answers {summary['answers']}; skipped {list(skipped)}")
    print(f"  base top5 {summary['base_top5'][0]:.2f}")
    for key in conditions:
        v = summary[key]
        print(f"  {key:>20}: top1 {v['top1'][0]:.2f}  top5 {v['top5'][0]:.2f} [{v['top5'][1]:.2f},{v['top5'][2]:.2f}]"
              f"  kept {v['kept'][0]:.2f}")
    return {"summary": summary, "records": records}


def task_swapdiag(model, tok, lens, lv, args):
    """Which swap convention works: raw vs vocab-centered lens vectors, editing
    every position vs skipping the attention-sink position 0. J-lens only."""
    lv_c = jspace.LensVectors(model, lens, center=True)
    conditions = {}
    for name, l in [("raw", lv), ("cent", lv_c)]:
        for skip in [0, 1]:
            for a in [1.0, 2.0]:
                conditions[f"{name}_skip{skip}_a{a:g}"] = {"lv": l, "kind": "jlens", "alpha": a, "skip": skip}
    args.no_verbal = False
    return task_swaps(model, tok, lens, lv, args, conditions)


def task_windowdiag(model, tok, lens, lv, args):
    """Which depth window and alpha make swaps act through the intermediate
    rather than writing the target token straight into the output?"""
    windows = [(0.38, 0.70), (0.38, 0.92), (0.50, 0.92)]
    conditions = {}
    for lo, hi in windows:
        layers = [l for l in lens.source_layers if lo <= depth(model, l) <= hi]
        for a in [1.0, 2.0]:
            conditions[f"clamp_d{int(100 * lo)}-{int(100 * hi)}_a{a:g}"] = {
                "lv": lv, "kind": "jlens", "alpha": a, "skip": 1, "layers": layers, "mode": "clamped"}
    conditions["clamp_logit_d38-92_a2"] = {"lv": lv, "kind": "logit", "alpha": 2.0, "skip": 1,
                                           "layers": band_layers(model, lens), "mode": "clamped"}
    args.no_verbal = True
    return task_swaps(model, tok, lens, lv, args, conditions)


def print_summary(name, s, conditions):
    print(f"{name}: {s['n_base_correct']}/{s['n_trials']} baseline-correct (skipped {s.get('n_skipped_tokenization', 0)})")
    for key in conditions:
        v = s[key]
        print(f"  {key:>16}: success {v['success'][0]:.2f} [{v['success'][1]:.2f},{v['success'][2]:.2f}]"
              f"  ctrl {v['ctrl_success'][0]:.2f} | kept-answer {v['kept_answer'][0]:.2f} (ctrl {v['ctrl_kept_answer'][0]:.2f})"
              f" | parrot {v['parrot'][0]:.2f}")


# --------------------------------------------------------------------------- #
# ignition
# --------------------------------------------------------------------------- #


@torch.no_grad()
def task_ignition(model, tok, lens, lv, args):
    with open(f"{EXP_DIR}/ignition.json") as f:
        data = json.load(f)
    countries = [c for c in data["countries_12"] if jspace.primary_token(tok, c) is not None]
    pairs = list(itertools.combinations(countries, 2))
    pairs = random.Random(0).sample(pairs, min(args.ignition_pairs, len(pairs)))
    alphas = torch.linspace(0, 1, 21)
    layers = lens.source_layers
    embed = model._embed_tokens
    share = torch.zeros(len(pairs), len(data["ctx_templates"]), len(layers) + 1, len(alphas))
    for pi, (A, B) in enumerate(pairs):
        a_id, b_id = jspace.primary_token(tok, A), jspace.primary_token(tok, B)
        ea, eb = embed.weight[a_id].float(), embed.weight[b_id].float()
        mix = (alphas[:, None].cuda() * ea + (1 - alphas[:, None].cuda()) * eb).to(embed.weight.dtype)
        for ti, tmpl in enumerate(data["ctx_templates"]):
            prefix, suffix = tmpl.split("{W}")
            ids = model.encode(prefix + A + suffix)
            pre_ids = model.encode(prefix.rstrip()) if prefix.strip() else None
            pos = pre_ids.shape[1] if pre_ids is not None else 0
            if ids[0, pos].item() != a_id:
                continue
            batch = ids.expand(len(alphas), -1)

            def hook(module, inputs, output, pos=pos, mix=mix):
                output = output.clone()
                output[:, pos] = mix
                return output

            handle = embed.register_forward_hook(hook)
            try:
                res = jspace.residuals_batched(model, batch, layers + [model.n_layers - 1])
            finally:
                handle.remove()
            for li, l in enumerate(layers):
                sc = lv.scores(l, res[l][:, pos])  # [n_alpha, vocab]
                share[pi, ti, li] = rr_share(sc, a_id, b_id)
            final = model.unembed(res[model.n_layers - 1][:, pos]).float()
            share[pi, ti, -1] = rr_share(final, a_id, b_id)
    out = {"pairs": pairs, "alphas": alphas.tolist(), "layers": layers + ["output"],
           "depth": [depth(model, l) for l in layers] + [1.0]}
    # per layer: mean 10->90% transition width (in alpha) of the A-share curve, and the
    # fraction of carriers that are undecided (share in [0.2, 0.8]) at each pair's
    # output-threshold alpha (bimodality / ignition signature)
    widths, undecided = [], []
    valid = share.abs().sum(-1) > 0  # [pairs, ctx, layers+1]
    # each pair's threshold alpha comes from its mean curve at the last band layer
    # (the output layer is uninformative: the next token after a country is not it)
    thr_li = layers.index(band_layers(model, lens)[-1])
    out["threshold_layer"] = layers[thr_li]
    thresholds = []
    for pi in range(len(pairs)):
        curve = share[pi, valid[pi, :, thr_li], thr_li].mean(0)
        thresholds.append(int((curve - 0.5).abs().argmin()))
    out["threshold_alpha"] = [alphas[t].item() for t in thresholds]
    for li in range(len(layers) + 1):
        w_l, u_l = [], []
        for pi in range(len(pairs)):
            curves = share[pi, valid[pi, :, li], li]
            if len(curves) == 0:
                continue
            for c in curves:
                w_l.append(transition_width(c, alphas))
            at = curves[:, thresholds[pi]]
            u_l.append(((at >= 0.2) & (at <= 0.8)).float().mean().item())
        widths.append(sum(w_l) / len(w_l))
        undecided.append(sum(u_l) / len(u_l))
    out["mean_transition_width"] = widths
    out["undecided_at_threshold"] = undecided
    out["share_mean"] = share.mean(1).tolist()  # [pairs, layers+1, alphas]
    for li, name in enumerate(out["layers"]):
        d = out["depth"][li]
        print(f"{str(name):>6} {100 * d:>4.0f}% | width {widths[li]:.3f} | undecided@thr {undecided[li]:.3f}")
    return out


def rr_share(scores, a_id, b_id):
    ra = (scores > scores[:, a_id : a_id + 1]).sum(-1).float() + 1
    rb = (scores > scores[:, b_id : b_id + 1]).sum(-1).float() + 1
    return ((1 / ra) / (1 / ra + 1 / rb)).cpu()


def transition_width(curve, alphas):
    """Alpha distance between share crossing 0.1 and 0.9 (1.0 if it never does)."""
    def first_cross(level):
        above = (curve >= level).nonzero()
        return alphas[above[0, 0]].item() if len(above) else None
    lo, hi = first_cross(0.1), first_cross(0.9)
    return 1.0 if lo is None or hi is None else abs(hi - lo)


# --------------------------------------------------------------------------- #


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--lens", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tasks", nargs="+", default=["band", "swaps", "ignition"])
    parser.add_argument("--heldout_offset", type=int, default=1000)
    parser.add_argument("--heldout_n", type=int, default=30)
    parser.add_argument("--ignition_pairs", type=int, default=16)
    parser.add_argument("--center", action="store_true", help="vocab-centered lens vectors")
    parser.add_argument("--swap_skip", type=int, default=1, help="leading positions left unedited")
    parser.add_argument("--swap_window", type=float, nargs=2, default=[0.38, 0.70],
                        help="depth range of the layers swaps are applied at")
    parser.add_argument("--no_verbal", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    hf, tok, model, lens = load(args.model, args.lens)
    lv = jspace.LensVectors(model, lens, center=args.center)
    print(model, lens, f"band layers {band_layers(model, lens)}")
    for task in args.tasks:
        start = time.perf_counter()
        print(f"\n===== {task}")
        if task == "band":
            res = task_band(model, lens, lv, args)
        elif task == "swaps":
            res = task_swaps(model, tok, lens, lv, args)
        elif task == "swapdiag":
            res = task_swapdiag(model, tok, lens, lv, args)
        elif task == "verbal2":
            res = task_verbal2(model, tok, lens, lv, args)
        elif task == "verbal":
            res = task_verbal(model, tok, lens, lv, args)
        elif task == "windowdiag":
            res = task_windowdiag(model, tok, lens, lv, args)
        elif task == "ignition":
            res = task_ignition(model, tok, lens, lv, args)
        else:
            raise ValueError(task)
        res["model"], res["lens"] = args.model, args.lens
        with open(os.path.join(args.out, f"{task}.json"), "w") as f:
            json.dump(res, f)
        print(f"[{task} done in {time.perf_counter() - start:.0f}s]")


if __name__ == "__main__":
    main()
