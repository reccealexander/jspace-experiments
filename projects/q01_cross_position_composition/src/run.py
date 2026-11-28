"""Q01 runner: cross-position vs same-site second-order interactions of J-lens concepts.

usage (from ~/mechinterp):
  python projects/q01_cross_position_composition/src/run.py --config <yaml> [--device cpu]

Resumable: one JSON line per (item, layer) in <out_dir>/<family>.jsonl; finished keys
are skipped on restart. Writes <out_dir>/DONE only after every family and the
summary have been written.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.getcwd())

import jlens  # noqa: E402
import jspace  # noqa: E402

from q01 import data as D  # noqa: E402
from q01.attribution import attribute  # noqa: E402
from q01.directions import Directions, SigmaSampler, load_texts, residual_samples  # noqa: E402
from q01.heads import broadcast_heads, ov_gains  # noqa: E402
from q01.interact import finite_interaction, mixed_partial, route_decomposition, scalar_rev_rev  # noqa: E402
from q01.metrics import best_rank, centered, contrast, cos, deflate, identifies, margin  # noqa: E402
from q01.model import Pert, Q3  # noqa: E402
from q01.tape import TAPE  # noqa: E402

CONTROL_KINDS = ("sx0", "sx1", "ix", "ux")


def layers_at(n_layers, source_layers, depths):
    return sorted({min(source_layers, key=lambda l: abs(l / (n_layers - 1) - d)) for d in depths})


def word_tokens(tok, vocab, n, seed):
    """Random word-like single tokens (leading space, alphabetic, len >= 4)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    while len(out) < n:
        t = int(torch.randint(0, vocab, (1,), generator=g))
        s = tok.decode([t])
        if s.startswith(" ") and s[1:].isalpha() and len(s) >= 5:
            out.append(t)
    return out


class Runner:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.out = cfg["out_dir"]
        os.makedirs(self.out, exist_ok=True)
        t0 = time.perf_counter()
        self.model = Q3.load(cfg["model"], device=device, dtype=torch.float32)
        self.tok = self.model.tok
        self.lens = jlens.JacobianLens.load(cfg["lens"])
        self.dirs = Directions(self.model, self.lens)
        self.V = self.model.hf.lm_head.weight.shape[0]
        self.layers = layers_at(self.model.n_layers, self.lens.source_layers, cfg["depths"])
        self.gindex = D.gloss_index(cfg.get("gloss", ""))
        self.log(f"loaded {cfg['model']} in {time.perf_counter() - t0:.0f}s; layers {self.layers}")
        self.sigma = self._sigma()
        self.timings: dict[str, list] = {}

    def log(self, msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    def _sigma(self):
        path = os.path.join(self.out, "sigma_samples.pt")
        if os.path.exists(path):
            samples = torch.load(path)
        else:
            sc = self.cfg["sigma"]
            texts = load_texts(sc["texts"], sc["n_texts"])
            samples = residual_samples(self.model, texts, self.layers)
            torch.save(samples, path)
        dm = self.cfg["sigma"].get("drop_massive", 3)
        out = {l: SigmaSampler(samples[l].to(self.model.device), drop_massive=dm) for l in self.layers}
        self.log("sigma samples: " + ", ".join(f"L{l}: {len(samples[l])}" for l in self.layers)
                 + f"; massive dims dropped {[s.massive.tolist() for s in out.values()][:1]}")
        return out

    # ------------------------------------------------------------------------------
    def ids_for(self, word):
        return D.answer_ids(self.tok, self.gindex, word) if word else []

    def tok1(self, word):
        return jspace.primary_token(self.tok, word) if word else None

    def timed(self, name, fn, *a, **k):
        t = time.perf_counter()
        r = fn(*a, **k)
        self.timings.setdefault(name, []).append(time.perf_counter() - t)
        return r

    def run_family(self, fam):
        fcfg = self.cfg["families"][fam]
        build = {"F1": D.f1_items, "F2": D.f2_items, "F3": D.f3_items}[fam]
        kwargs = {k: v for k, v in fcfg.items() if k in ("max_items", "n", "seed")}
        items = build(self.tok, **kwargs)
        path = os.path.join(self.out, f"{fam}.jsonl")
        done = set()
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    try:
                        done.add(json.loads(line)["key"])
                    except (json.JSONDecodeError, KeyError):
                        pass
        self.log(f"{fam}: {len(items)} items x {len(self.layers)} layers, {len(done)} done")
        t0 = time.perf_counter()
        n_new = 0
        with open(path, "a") as f:
            for it in items:
                for layer in self.layers:
                    key = f"{it['name']}|{layer}"
                    if key in done:
                        continue
                    row = self.run_item(it, layer, fcfg)
                    row["key"] = key
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    n_new += 1
                    if n_new % 10 == 0:
                        self.log(f"{fam}: {n_new} new rows, {time.perf_counter() - t0:.0f}s")
        self.log(f"{fam} done: {n_new} new rows in {time.perf_counter() - t0:.0f}s")

    # ------------------------------------------------------------------------------
    def run_item(self, it, layer, fcfg):
        m, cfg = self.model, self.cfg
        ids = m.encode(it["text"])
        T = ids.shape[1]
        assert T - 1 == it["pos"]["T"], (it["name"], T, it["pos"])
        z0, rec = m.record_clean(ids, layers=[layer])
        h = rec[layer]
        tgt = self.ids_for(it["target"])
        tgt_cf = self.ids_for(it.get("target_cf"))
        top1 = int(z0.argmax())
        row = {"family": it["family"], "name": it["name"], "item": it["item"], "variant": it["variant"],
               "category": it["category"], "layer": layer, "depth": layer / (m.n_layers - 1),
               "T": T, "target": it["target"], "top1": self.tok.decode([top1]),
               "correct": int(top1 in tgt), "clean_rank": best_rank(z0, tgt)}
        pos = dict(it["pos"])
        words = it["words"]
        gen = torch.Generator().manual_seed(zlib.crc32(f"{it['name']}|{layer}".encode()))
        dirs = self.dirs

        tokA, tokB = self.tok1(words["A"]), self.tok1(words["B"])
        if tokA is None or tokB is None:
            row["skipped"] = "multi-token concept"
            return row
        if it["family"] == "F2":  # choose the bridge entity's position on the clean run
            sc = dirs.lens_scores(layer, h[1:T - 1])  # positions 1..T-2
            ranks = (sc > sc[:, tokA:tokA + 1]).sum(-1) + 1
            ranks[pos["B"] - 1] = 10 ** 9
            pos["A"] = int(ranks.argmin()) + 1
            row["A_pos_rank"] = int(ranks.min())
        # J-lens activity of the concepts at their own sites (covariate)
        for k in ("A", "B"):
            sc = dirs.lens_scores(layer, h[pos[k]])
            t = tokA if k == "A" else tokB
            row[f"lens_rank_{k}"] = int((sc > sc[t]).sum()) + 1
        row["pos"] = pos

        uA, uB = dirs.jlens(layer, [tokA])[0], dirs.jlens(layer, [tokB])[0]
        lA, lB = dirs.logit([tokA])[0], dirs.logit([tokB])[0]
        sig = self.sigma[layer]
        s1, s2 = sig.sample(gen, 2).to(m.dtype), sig.sample(gen, 2).to(m.dtype)
        iso = dirs.isotropic(gen, 2)
        rw = word_tokens(self.tok, self.V, 2, zlib.crc32(it["name"].encode()) + layer)
        uR = dirs.jlens(layer, rw)
        A, B, Tp = pos["A"], pos["B"], pos["T"]
        rivals_rel = [self.ids_for(w) for w in it["rivals_rel"].values()]
        rivals_arg = [self.ids_for(w) for w in it["rivals_arg"].values()]

        pairs = []  # (kind, posA, vecA, posB, vecB, target ids)
        if it["family"] in ("F1", "F2"):
            pairs += [("jx", A, uA, B, uB, tgt), ("jsA", A, uA, A, uB, tgt), ("jsT", Tp, uA, Tp, uB, tgt),
                      ("lx", A, lA, B, lB, tgt), ("sx0", A, s1[0], B, s1[1], tgt),
                      ("sx1", A, s2[0], B, s2[1], tgt), ("ix", A, iso[0], B, iso[1], tgt),
                      ("ux", A, uR[0], B, uR[1], tgt)]
            tok_cf = self.tok1(words.get("A_cf"))
            if tok_cf is not None and tgt_cf:
                pairs.append(("mx", A, dirs.jlens(layer, [tok_cf])[0], B, uB, tgt_cf))
            if it["family"] == "F1":
                dA = self._diff(it["text_nat"], it["text_slot"], layer, A)
                dB = self._diff(it["text_nat"], it["text_relx"], layer, B)
                if dA is not None and dB is not None:
                    pairs += [("dx", A, dA, B, dB, tgt), ("dJ", A, dA, B, uB, tgt)]
        else:  # F3 binding
            tokO = self.tok1(words["A_other"])
            uO = dirs.jlens(layer, [tokO])[0]
            E1 = pos["E_first"]
            pairs += [("bound", A, uA, B, uB, tgt), ("unbound", pos["A_other"], uO, B, uB, tgt),
                      ("match", E1, uB, B, uB, tgt), ("jsT", Tp, uA, Tp, uB, tgt),
                      ("lx", A, lA, B, lB, tgt), ("sx0", A, s1[0], B, s1[1], tgt),
                      ("sx1", A, s2[0], B, s2[1], tgt), ("ix", A, iso[0], B, iso[1], tgt),
                      ("ux", A, uR[0], B, uR[1], tgt)]
            other_city = next(c for c in D.F3_CITIES if c not in (words["A"], words["A_other"]))
            other_ent = next(e for e in D.F3_ENTITIES if e not in it["text"])
            dA = self._diff(it["text"], it["text"][:self._char(it, "A")] + other_city
                            + it["text"][self._char(it, "A") + len(words["A"]):], layer, A)
            q0 = it["text"].rindex(words["B"])
            dB = self._diff(it["text"], it["text"][:q0] + other_ent + it["text"][q0 + len(words["B"]):], layer, B)
            if dA is not None and dB is not None:
                pairs.append(("dx", A, dA, B, dB, tgt))
        wanted = fcfg.get("kinds")
        if wanted:
            pairs = [p for p in pairs if p[0] in wanted]

        z0_record = TAPE.clean  # record_clean above; _diff may re-record, so restore below
        res, Is = {}, {}
        c_bind = margin(tgt, tgt_cf, self.V, m.device) if it["family"] == "F3" and tgt_cf else None
        for kind, pa_pos, va, pb_pos, vb, target in pairs:
            TAPE.clean = z0_record
            pa = Pert(layer, pa_pos, h[pa_pos].norm() * va.to(m.dtype))
            pb = Pert(layer, pb_pos, h[pb_pos].norm() * vb.to(m.dtype))
            r = {"posA": pa_pos, "posB": pb_pos, "cross": int(pa_pos != pb_pos)}
            I, ga, gb = self.timed("mixed_partial", mixed_partial, m, ids, pa, pb, with_first=True)
            Is[kind] = I
            c = contrast(target, self.V, m.device)
            r.update({
                "rank_I": best_rank(I, target), "rank_negI": best_rank(-I, target),
                "rank_ga": best_rank(ga, target), "rank_gb": best_rank(gb, target),
                "rank_sum": best_rank(ga + gb, target),
                "cI": (c @ I).item(), "cga": (c @ ga).item(), "cgb": (c @ gb).item(),
                "norm_I": centered(I).norm().item(), "norm_ga": centered(ga).norm().item(),
                "norm_gb": centered(gb).norm().item(),
            })
            r["strength"] = r["norm_I"] / max((r["norm_ga"] * r["norm_gb"]) ** 0.5, 1e-30)
            if rivals_rel and kind != "mx":  # mx targets another argument's answer
                r["ident_rel"] = identifies(I, target, rivals_rel)
                r["ident_rel_sum"] = identifies(ga + gb, target, rivals_rel)
            if rivals_arg and kind != "mx":
                r["ident_arg"] = identifies(I, target, rivals_arg)
                r["ident_arg_sum"] = identifies(ga + gb, target, rivals_arg)
            if c_bind is not None:
                r["bind_I"] = (c_bind @ I).item()
                r["bind_ga"], r["bind_gb"] = (c_bind @ ga).item(), (c_bind @ gb).item()
            fd = self.timed("finite", finite_interaction, m, ids, pa, pb, cfg["fd_eps"])
            for e, d2 in zip(cfg["fd_eps"], fd, strict=True):
                r[f"rank_fd{e:g}"] = best_rank(d2, target)
                r[f"cos_fd{e:g}"] = cos(d2, I)
            if kind in cfg["decompose_kinds"] or cfg.get("check_all"):
                ex = self.timed("rev_rev", scalar_rev_rev, m, ids, pa, pb, c)
                r["check_relerr"] = abs(ex - r["cI"]) / max(abs(ex), 1e-12)
            if kind in cfg["decompose_kinds"]:
                dec = self.timed("routes", route_decomposition, m, ids, pa, pb)
                tot = sum(dec.values())
                r["additivity_relerr"] = (centered(tot - I).norm() / centered(I).norm().clamp_min(1e-30)).item()
                for name, Ir in dec.items():
                    r[f"route_{name}_rank"] = best_rank(Ir, target)
                    r[f"route_{name}_cI"] = (c @ Ir).item()
                    r[f"route_{name}_norm"] = centered(Ir).norm().item()
                    if c_bind is not None:
                        r[f"route_{name}_bind"] = (c_bind @ Ir).item()
                If = self.timed("frozen", mixed_partial, m, ids, pa, pb, frozen_pattern=True)
                r["frozen_rank"] = best_rank(If, target)
                r["frozen_norm_ratio"] = centered(If).norm().item() / max(r["norm_I"], 1e-30)
                r["frozen_cos"] = cos(If, I)
            if kind in cfg["attribute_kinds"]:
                cc = c_bind if c_bind is not None else c
                att = self.timed("attribute", attribute, m, ids, pa, pb, cc,
                                 positions={"A": pa_pos, "B": pb_pos, "T": Tp} if pa_pos != Tp else {"T": Tp})
                r["attr_total"] = att["total"]
                r["attr_by_group"] = att["by_group"]
                r["attr_by_layer"] = {g: [round(x, 8) for x in v] for g, v in att["by_layer"].items()
                                      if g in ("pv", "mlp", "score", "softmax", "norm")}
                r["attr_by_pos"] = att["by_pos"]
                heads = {}
                for g, M in att["heads"].items():
                    flat = M.flatten()
                    top = flat.abs().topk(min(8, flat.numel())).indices
                    heads[g] = [[int(i // M.shape[1]), int(i % M.shape[1]), float(flat[i])] for i in top]
                r["attr_top_heads"] = heads
                r["attr_heads_full"] = {g: M.to(torch.float32).tolist() for g, M in att["heads"].items()} \
                    if cfg.get("save_full_heads") else None
            if kind in cfg.get("readout_kinds", ()):
                top = centered(I).topk(8).indices.tolist()
                r["readout_I"] = [self.tok.decode([t]) for t in top]
            res[kind] = r
        # deflate the pair-independent component (mean control interaction direction)
        ctrl = [centered(Is[k].float()) for k in CONTROL_KINDS if k in Is]
        if ctrl:
            e = torch.stack([v / v.norm().clamp_min(1e-30) for v in ctrl]).mean(0)
            e = e / e.norm().clamp_min(1e-30)
            for kind, r in res.items():
                tgt_k = tgt_cf if kind == "mx" else tgt
                r["rank_I_defl"] = best_rank(deflate(Is[kind], e), tgt_k)
                r["cos_ctrl"] = cos(Is[kind], e)
        row["pairs"] = res
        TAPE.reset()
        return row

    def _char(self, it, key):
        """Character start of the queried city's mention in an F3 text."""
        text, w = it["text"], it["words"][key]
        first = text.index(w)
        return first

    @torch.no_grad()
    def _diff(self, text, text_cf, layer, p):
        """Activation-difference direction h_l[p](text) - h_l[p](text_cf), unit norm;
        None if the two texts do not tokenize to the same length."""
        a, b = self.model.encode(text), self.model.encode(text_cf)
        if a.shape != b.shape:
            return None
        saved = TAPE.clean
        _, ra = self.model.run(a, record_layers=(layer,), batch=1)
        _, rb = self.model.run(b, record_layers=(layer,), batch=1)
        TAPE.clean = saved
        d = ra[layer][0, p] - rb[layer][0, p]
        n = d.norm()
        return None if n < 1e-6 else d / n

    # ------------------------------------------------------------------------------
    def run_heads(self):
        path = os.path.join(self.out, "heads.json")
        if os.path.exists(path):
            return
        hc = self.cfg["heads"]
        lo, hi = hc["band"]
        L = self.model.n_layers
        band = [l for l in range(1, L) if lo <= l / (L - 1) <= hi]
        toks = word_tokens(self.tok, self.V, hc["n_tokens"], 1234)
        gains = ov_gains(self.model, self.dirs, band, toks)
        out = {"band": band, "gains": {l: g.tolist() for l, g in gains.items()},
               "top1pct": broadcast_heads(gains, 0.01), "top5pct": broadcast_heads(gains, 0.05)}
        with open(path, "w") as f:
            json.dump(out, f)
        self.log(f"broadcast heads (top 1%): {out['top1pct']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = args.device or cfg.get("device", "cuda")
    torch.manual_seed(0)
    r = Runner(cfg, device)
    if cfg.get("heads", {}).get("enabled"):
        r.run_heads()
    for fam in cfg["families"]:
        r.run_family(fam)
    timings = {k: {"n": len(v), "mean_s": sum(v) / len(v)} for k, v in r.timings.items()}
    with open(os.path.join(r.out, "timings.json"), "w") as f:
        json.dump(timings, f, indent=1)
    r.log(f"timings: {timings}")
    from analyze import analyze

    analyze(r.out)
    with open(os.path.join(r.out, "DONE"), "w") as f:
        f.write(time.strftime("%F %T") + "\n")


if __name__ == "__main__":
    main()
