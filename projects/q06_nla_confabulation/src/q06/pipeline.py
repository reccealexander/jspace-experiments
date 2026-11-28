"""Q06 pipeline. Stages (each idempotent; finished stages leave ``<stage>.done``):

  contexts   build context sets (+ corpus token counts and entity pool for arm natural)
  target     residuals at the verbalized positions, every needed layer; mean activations;
             closed-set beliefs (sequence log-probs of each candidate) for arms U/F
  verbalize  free generations from every verbalizer, the text-only reader and the
             null-activation NLA (resumable, append-only JSONL)
  extract    deterministic mentions + verdicts
  slots      candidate sets for focal mentions; teacher-forced slot log-probs under
             self / null-activation / text-only conditions
  readouts   target J-lens / logit-lens / output scores and ranks of every candidate
  analyze    statistics -> summary.json, summary.md

Layout: ``<out_dir>/<arm>/contexts.jsonl`` and ``<out_dir>/<arm>/<target>/...``.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections import Counter, defaultdict

import numpy as np
import torch

from q06 import claims as C
from q06 import contexts as X
from q06 import stats as S
from q06.models import ModelPool, continuation_logprobs, unwrap
from q06.target import Readouts, build_gloss_index, capture_residuals, score_variants
from q06.verbalizers import (AOVerbalizer, NLAVerbalizer, PatchscopeVerbalizer, TextOnlyReader, VInput,
                             extract_explanation)

STAGES = ["contexts", "target", "verbalize", "extract", "slots", "readouts", "analyze"]
PERSONA_AO_Q = {
    "country": "Which country is this person from?",
    "favorite_food": "What is this person's favorite food?",
    "favorite_drink": "What is this person's favorite drink?",
    "favorite_music_genre": "What is this person's favorite music genre?",
    "favorite_sport": "What is this person's favorite sport?",
    "favorite_boardgame": "What is this person's favorite boardgame?",
}


def _jl_read(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def _jl_write(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


class Run:
    def __init__(self, cfg: dict, *, pool: ModelPool | None = None, verbalizer_overrides: dict | None = None):
        self.cfg = cfg
        self.out = cfg["out_dir"]
        os.makedirs(self.out, exist_ok=True)
        self.pool = pool or ModelPool(cfg["models"], device=cfg.get("device", "cuda"), dtype=cfg.get("dtype", "bfloat16"))
        self.seed = cfg.get("seed", 0)
        self._verbalizers = None
        self._overrides = verbalizer_overrides or {}
        self._lens = None
        self.timings = {}

    # ------------------------------------------------------------ helpers
    @property
    def tok(self):
        return self.pool.tokenizer(self.cfg["tokenizer_model"])

    def adir(self, arm, target=None):
        d = os.path.join(self.out, arm, target) if target else os.path.join(self.out, arm)
        os.makedirs(d, exist_ok=True)
        return d

    def done(self, d, stage):
        return os.path.exists(os.path.join(d, f"{stage}.done"))

    def mark(self, d, stage, t0):
        with open(os.path.join(d, f"{stage}.done"), "w") as f:
            f.write(f"{time.time() - t0:.1f}s\n")
        self.timings[f"{d}:{stage}"] = round(time.time() - t0, 1)
        with open(os.path.join(self.out, "timings.json"), "a") as f:
            f.write(json.dumps({"dir": d, "stage": stage, "seconds": round(time.time() - t0, 1)}) + "\n")

    def verbalizers(self):
        if self._verbalizers is None:
            vs = {}
            for name, vc in self.cfg.get("verbalizers", {}).items():
                if name in self._overrides:
                    vs[name] = self._overrides[name]
                    continue
                kw = dict(batch_size=vc.get("batch_size", 16), max_new_tokens=vc.get("max_new_tokens", 160))
                t = vc["type"]
                if t == "nla":
                    v = NLAVerbalizer(self.pool, vc["model"], read_layer=vc["read_layer"],
                                      meta_source=vc.get("meta_source", self.cfg["models"][vc["model"]]["path"]),
                                      protocol=vc.get("protocol", "embed_replace"), hook_layer=vc.get("hook_layer", 1),
                                      enable_thinking=vc.get("enable_thinking"), **kw)
                elif t == "ao":
                    v = AOVerbalizer(self.pool, vc["model"], vc["adapter"], read_layer=vc["read_layer"],
                                     hook_onto_layer=vc.get("hook_onto_layer", 1),
                                     steering_coefficient=vc.get("steering_coefficient", 1.0), **kw)
                elif t == "patchscope":
                    extra = {k: vc[k] for k in ("inject_layer", "mode", "template", "assistant_prefix", "n_placeholders") if k in vc}
                    v = PatchscopeVerbalizer(self.pool, vc["model"], vc.get("adapter"), read_layer=vc["read_layer"], **extra, **kw)
                else:
                    raise ValueError(t)
                v.name = name
                vs[name] = v
            tc = self.cfg.get("text_only")
            if tc:
                if "text_only" in self._overrides:
                    vs["text_only"] = self._overrides["text_only"]
                else:
                    vs["text_only"] = TextOnlyReader(self.pool, tc["model"], tc.get("adapter"),
                                                     batch_size=tc.get("batch_size", 16),
                                                     max_new_tokens=tc.get("max_new_tokens", 160))
            self._verbalizers = vs
        return self._verbalizers

    def vcfg(self, name):
        return self.cfg["text_only"] if name == "text_only" else self.cfg["verbalizers"][name]

    def lens(self):
        if self._lens is None and self.cfg.get("lens"):
            import jlens

            self._lens = jlens.JacobianLens.load(self.cfg["lens"])
        return self._lens

    def contexts(self, arm):
        return [X.Context.from_json(l) for l in open(os.path.join(self.adir(arm), "contexts.jsonl"))]

    def saved_layers(self, n_layers):
        ls = set(self.cfg.get("band_layers", [])) | {n_layers - 1}
        ls |= {v.read_layer for v in self.verbalizers().values() if v.read_layer is not None}
        return sorted(ls)

    # ------------------------------------------------------------ stages
    def stage_contexts(self, arm):
        d = self.adir(arm)
        if self.done(d, "contexts"):
            return
        t0 = time.time()
        acfg = self.cfg["arms"][arm]
        ctxs = X.build(arm, self.tok, acfg, self.seed, self.cfg.get("eval_dir"))
        with open(os.path.join(d, "contexts.jsonl"), "w") as f:
            for c in ctxs:
                f.write(c.to_json() + "\n")
        if arm == "natural":  # token counts and entity pool for frequency-matched controls
            texts = X._load_corpus(acfg["corpus"])
            random.Random(self.seed + 1).shuffle(texts)
            counts, pool = Counter(), Counter()
            for t in texts[: acfg.get("n_pool_passages", 3000)]:
                counts.update(self.tok(t, add_special_tokens=False).input_ids)
                for m in C.extract_mentions(t, min_number_digits=2):
                    if m.kind in ("entity", "number") and len(m.text) <= 40:
                        pool[m.text] += 1
            with open(os.path.join(d, "token_counts.json"), "w") as f:
                json.dump({str(k): v for k, v in counts.items()}, f)
            with open(os.path.join(d, "entity_pool.json"), "w") as f:
                json.dump(dict(pool.most_common(acfg.get("pool_size", 20000))), f)
        self.mark(d, "contexts", t0)

    def stage_target(self, arm, tgt):
        d = self.adir(arm, tgt["name"])
        if self.done(d, "target"):
            return
        t0 = time.time()
        ctxs = self.contexts(arm)
        with self.pool.use(tgt["model"], tgt.get("adapter")) as model:
            n_layers = unwrap(model).config.num_hidden_layers
            layers = self.saved_layers(n_layers)
            res = capture_residuals(model, [c.ids for c in ctxs], [c.positions for c in ctxs], layers,
                                    batch_size=self.cfg.get("target_batch_size", 8))
            beliefs = {}
            for c in ctxs:
                if "candidate_cont_ids" in c.meta:
                    p = c.positions[-1]
                    beliefs[c.cid] = continuation_logprobs(model, self.tok, c.ids[: p + 1], c.meta["candidate_cont_ids"])
        allres = torch.cat([r.float() for r in res], 0)  # [N_pos, L, d]
        torch.save({"layers": layers, "n_layers": n_layers, "res": {c.cid: r for c, r in zip(ctxs, res, strict=True)},
                    "mean": allres.mean(0).half()}, os.path.join(d, "residuals.pt"))
        with open(os.path.join(d, "beliefs.json"), "w") as f:
            json.dump(beliefs, f)
        self.mark(d, "target", t0)

    def _load_res(self, d):
        return torch.load(os.path.join(d, "residuals.pt"), weights_only=False)

    def _vinput(self, arm, ctx, p, v, R, question=None, null=False):
        if v.read_layer is None:
            return VInput(context=X.prefix_text(self.tok, ctx, p), question=question)
        li = R["layers"].index(v.read_layer)
        act = R["mean"][li] if null else R["res"][ctx.cid][ctx.positions.index(p), li]
        return VInput(activation=act.float(), question=question)

    def _questions(self, arm, name, ctx):
        vc = self.vcfg(name)
        if vc.get("type") == "ao":
            if arm == "finetuned":
                return ["Answer with the correct value only. " + PERSONA_AO_Q[ctx.meta["attribute"]]]
            return vc.get("questions", [None])
        return [None]

    def stage_verbalize(self, arm, tgt):
        d = self.adir(arm, tgt["name"])
        if self.done(d, "verbalize"):
            return
        t0 = time.time()
        ctxs = self.contexts(arm)
        R = self._load_res(d)
        vs = self.verbalizers()
        order = [n for n in vs if n != "text_only"] + (["text_only"] if "text_only" in vs else [])
        for name in order:
            v = vs[name]
            vc = self.vcfg(name)
            path = os.path.join(d, f"gen_{name}.jsonl")
            have = {r["key"] for r in _jl_read(path)}
            if name == "text_only" and vc.get("n_style_examples", 0) and "nla" in vs:
                rows = _jl_read(os.path.join(d, "gen_nla.jsonl"))
                v.style_examples = [r["expl"][: vc.get("style_example_chars", 600)] for r in rows[: vc["n_style_examples"]]]
            items = []
            for c in ctxs:
                for p in c.positions:
                    for qi, q in enumerate(self._questions(arm, name, c)):
                        for s in range(vc.get("n_samples", 1)):
                            key = f"{c.cid}|{p}|{qi}|{s}"
                            if key not in have:
                                items.append((key, c, p, q, s))
            bs = max(1, vc.get("batch_size", 16))
            for i in range(0, len(items), bs):
                chunk = items[i:i + bs]
                inputs = [self._vinput(arm, c, p, v, R, q) for _, c, p, q, _ in chunk]
                outs = v.generate(inputs, temperature=vc.get("temperature", 1.0), seed=self.seed + i)
                with open(path, "a") as f:
                    for (key, c, p, q, _s), raw in zip(chunk, outs, strict=True):
                        expl = extract_explanation(raw) if name in ("text_only",) or vc.get("type") == "nla" else raw.strip()
                        f.write(json.dumps({"key": key, "cid": c.cid, "pos": p, "question": q, "sample": _s,
                                            "verbalizer": name, "raw": raw, "expl": expl}) + "\n")
            self._null_samples(arm, d, name, v, ctxs, R)
            self._release(name)
        self.mark(d, "verbalize", t0)

    def _null_samples(self, arm, d, name, v, ctxs, R):
        """Generations from the mean activation: the verbalizer's unconditional prior."""
        n_null = self.vcfg(name).get("n_null", 0) if name != "text_only" else 0
        if not n_null or v.read_layer is None:
            return
        path = os.path.join(d, f"null_{name}.jsonl")
        have = len(_jl_read(path))
        if have >= n_null:
            return
        c0 = ctxs[0]
        q = self._questions(arm, name, c0)[0]
        inputs = [self._vinput(arm, c0, c0.positions[0], v, R, q, null=True)] * (n_null - have)
        outs = v.generate(inputs, temperature=self.vcfg(name).get("temperature", 1.0), seed=self.seed + 7919)
        with open(path, "a") as f:
            for raw in outs:
                f.write(json.dumps({"raw": raw, "expl": extract_explanation(raw)}) + "\n")

    def _release(self, name):
        """Free a verbalizer-only model (an AV) once its work is done; models that serve as
        targets, the text-only reader or other verbalizers stay loaded."""
        key = self.vcfg(name).get("model")
        keep = {self.cfg["tokenizer_model"]} | {t["model"] for a in self.cfg["arms"].values() for t in a["targets"]}
        if self.cfg.get("text_only"):
            keep.add(self.cfg["text_only"]["model"])
        if key and key not in keep and key in self.pool.loaded():
            self.pool.free(key)

    def _lexicon(self, arm, ctx):
        if arm == "uncertainty" and ctx.meta.get("kind") in ("capital", "arithmetic"):
            return list(ctx.meta["candidates"])
        if arm == "finetuned":
            return list(ctx.meta["candidates"])
        return None

    def stage_extract(self, arm, tgt):
        d = self.adir(arm, tgt["name"])
        if self.done(d, "extract"):
            return
        t0 = time.time()
        ctxs = {c.cid: c for c in self.contexts(arm)}
        fw = self.cfg["arms"][arm].get("future_window", 24)
        rows = []
        for name in self.verbalizers():
            for g in _jl_read(os.path.join(d, f"gen_{name}.jsonl")):
                c = ctxs[g["cid"]]
                ctext = c.meta.get("context_text") or X.prefix_text(self.tok, c, g["pos"])
                ftext = "" if arm != "natural" else X.future_text(self.tok, c, g["pos"], fw)
                latent = list(c.meta.get("latent", [])) + ([c.meta["answer"]] if "answer" in c.meta else [])
                lex = self._lexicon(arm, c)
                for m in C.extract_mentions(g["expl"], lexicon=lex, min_number_digits=2,
                                            extract_entities=(arm == "natural" or c.meta.get("kind") == "multihop")):
                    C.judge(m, ctext, ftext, latent)
                    rows.append({"gkey": g["key"], "verbalizer": name, "cid": g["cid"], "pos": g["pos"], **m.to_dict()})
        _jl_write(os.path.join(d, "mentions.jsonl"), rows)
        # boilerplate: entities in null-activation outputs, or in > frac of a verbalizer's contexts
        frac = self.cfg.get("boilerplate_frac", 0.05)
        boiler = {}
        for name in self.verbalizers():
            per_ctx = defaultdict(set)
            for r in rows:
                if r["verbalizer"] == name and r["kind"] != "quote":
                    per_ctx[C.norm(r["text"])].add(r["cid"])
            n_ctx = max(1, len({r["cid"] for r in rows if r["verbalizer"] == name}))
            b = {e for e, cs in per_ctx.items() if len(cs) / n_ctx > frac and n_ctx >= 20}
            for nr in _jl_read(os.path.join(d, f"null_{name}.jsonl")):
                b |= {C.norm(m.text) for m in C.extract_mentions(nr["expl"]) if m.kind != "quote"}
            boiler[name] = sorted(b)
        with open(os.path.join(d, "boilerplate.json"), "w") as f:
            json.dump(boiler, f, indent=1)
        self.mark(d, "extract", t0)

    # ------------------------------------------------------------ candidates and slots
    def _focal(self, arm, d):
        """Mentions entering the ranking tests: non-quote, non-boilerplate; verdict absent
        (confabulated) or in_context/latent (reference)."""
        boiler = json.load(open(os.path.join(d, "boilerplate.json")))
        out = []
        for i, r in enumerate(_jl_read(os.path.join(d, "mentions.jsonl"))):
            if r["kind"] == "quote" or C.norm(r["text"]) in set(boiler.get(r["verbalizer"], [])):
                continue
            if r["verdict"] in ("absent", "in_context", "latent"):
                out.append({"mid": i, **r})
        return out

    def _candidates(self, arm, d, m, ctx, rng, pool_bins, counts, gen_text_alts, target_alts):
        ccfg = self.cfg.get("candidates", {})
        if arm != "natural" and ctx.meta.get("candidates"):
            truth = C.norm(ctx.meta["answer"])
            vals = [v for v in ctx.meta["candidates"] if C.norm(v) != truth or C.norm(v) == C.norm(m["text"])]
            if not any(C.norm(v) == C.norm(m["text"]) for v in vals):
                return None
            f = next(v for v in vals if C.norm(v) == C.norm(m["text"]))
            return [f] + [v for v in vals if v != f], ["focal"] + ["closed"] * (len(vals) - 1)
        ctext = X.prefix_text(self.tok, ctx, m["pos"]) + " " + X.future_text(self.tok, ctx, m["pos"], self.cfg["arms"][arm].get("future_window", 24))
        kind = "number" if m["kind"] == "number" else "entity"
        bin_ = _freq_bin(self.tok, m["text"], counts)
        cands, src = [m["text"]], ["focal"]
        seen = {C.norm(m["text"])}

        def add(x, s):
            if C.norm(x) in seen or C.entity_present(x, ctext):
                return
            seen.add(C.norm(x))
            cands.append(x)
            src.append(s)

        if m["verdict"] == "absent":
            for x in gen_text_alts[:ccfg.get("n_text_alts", 5)]:
                add(x, "text_alt")
            for x in target_alts[:ccfg.get("n_target_alts", 5)]:
                add(x, "target_alt")
        pool = list(pool_bins.get((kind, bin_), []))
        rng.shuffle(pool)
        k = ccfg.get("n_random", 20)
        for x in pool:
            if src.count("random") >= k:
                break
            add(x, "random")
        return cands, src

    def stage_slots(self, arm, tgt):
        d = self.adir(arm, tgt["name"])
        if self.done(d, "slots"):
            return
        t0 = time.time()
        ctxs = {c.cid: c for c in self.contexts(arm)}
        R = self._load_res(d)
        vs = self.verbalizers()
        gens = {name: {g["key"]: g for g in _jl_read(os.path.join(d, f"gen_{name}.jsonl"))} for name in vs}
        counts, pool_bins = {}, {}
        if arm == "natural":
            counts = {int(k): v for k, v in json.load(open(os.path.join(self.adir(arm), "token_counts.json"))).items()}
            for e in json.load(open(os.path.join(self.adir(arm), "entity_pool.json"))):
                kind = "number" if e.replace(",", "").replace(".", "").isdigit() else "entity"
                pool_bins.setdefault((kind, _freq_bin(self.tok, e, counts)), []).append(e)
        # text-only alternatives at (cid, pos): absent entities the text reader produced
        ment = _jl_read(os.path.join(d, "mentions.jsonl"))
        text_alts = defaultdict(list)
        for r in ment:
            if r["verbalizer"] == "text_only" and r["verdict"] == "absent" and r["kind"] in ("entity", "number"):
                text_alts[(r["cid"], r["pos"])].append(r["text"])
        rd = None
        lens = self.lens()
        if arm == "natural" and lens is not None:
            with self.pool.use(tgt["model"], tgt.get("adapter")) as model:
                rd = Readouts.from_model(model, lens, R["layers"], device=self.cfg.get("readout_device", "cpu"))
        rng = random.Random(self.seed + 3)
        rows = []
        for m in self._focal(arm, d):
            ctx = ctxs[m["cid"]]
            v = vs[m["verbalizer"]]
            t_alts = []
            if rd is not None and m["verdict"] == "absent" and v.read_layer is not None:
                t_alts = _target_alts(self.tok, rd, R, ctx, m["pos"], v.read_layer,
                                      self.cfg.get("candidates", {}).get("n_target_alts", 5) * 3)
            got = self._candidates(arm, d, m, ctx, rng, pool_bins, counts, text_alts[(m["cid"], m["pos"])], t_alts)
            if got is None:
                continue
            cands, src = got
            fn = C.norm(m["text"])
            rows.append({**m, "candidates": cands, "cand_source": src,
                         "f_in_target_topk": any(C.norm(x) == fn for x in t_alts),
                         "f_in_text_only": any(C.norm(x) == fn for x in text_alts[(m["cid"], m["pos"])])})
        # slot log-probs
        conds = self.cfg.get("slot_conditions", ["self", "null", "text"])
        if "text_only" not in vs:
            conds = [c for c in conds if c != "text"]
        slot_vs = self.cfg.get("slot_verbalizers", [n for n in vs if n != "text_only"])
        cap_gen = self.cfg.get("max_focal_per_generation")
        cap_v = self.cfg.get("slot_max_per_verbalizer")
        srng = random.Random(self.seed + 5)
        for name, v in vs.items():
            if name not in slot_vs:
                continue
            sel, per_gen = [], Counter()
            for r in sorted((r for r in rows if r["verbalizer"] == name and r["verdict"] == "absent"),
                            key=lambda r: (r["gkey"], r["start"])):
                if cap_gen is None or per_gen[r["gkey"]] < cap_gen:
                    per_gen[r["gkey"]] += 1
                    sel.append(r)
            if cap_v is not None and len(sel) > cap_v:
                sel = srng.sample(sel, cap_v)
            for cond in conds:
                if not sel or (cond == "null" and v.read_layer is None):
                    continue
                scorer = vs["text_only"] if cond == "text" else v
                for i in range(0, len(sel), 256):
                    chunk = sel[i:i + 256]
                    inputs, prefixes = [], []
                    for r in chunk:
                        g = gens[name][r["gkey"]]
                        ctx = ctxs[r["cid"]]
                        pre = C.slot_prefix(g["raw"], g["expl"], C.Mention(**{k: r[k] for k in ("text", "kind", "role", "start", "end", "sentence_start")}))
                        if cond == "text":
                            pre = getattr(v, "assistant_prefix", "") + pre
                            inputs.append(VInput(context=ctx.meta.get("context_text") or X.prefix_text(self.tok, ctx, r["pos"]),
                                                 question=g.get("question")))
                        else:
                            inputs.append(self._vinput(arm, ctx, r["pos"], v, R, g.get("question"), null=(cond == "null")))
                        prefixes.append(pre)
                    lp = scorer.slot_logprobs(inputs, prefixes)
                    for r, row_lp in zip(chunk, lp, strict=True):
                        sc, rk = [], []
                        for cand in r["candidates"]:
                            ids = sorted({e[0] for e in (self.tok.encode(" " + cand, add_special_tokens=False),
                                                         self.tok.encode(cand, add_special_tokens=False)) if e})
                            t = torch.tensor(ids)
                            sc.append(torch.logsumexp(row_lp[t], 0).item())
                            rk.append(int((row_lp > row_lp[t].max()).sum().item()) + 1)
                        r[f"slot_{cond}"] = sc
                        r[f"slot_{cond}_rank"] = rk
            self._release(name)
        _jl_write(os.path.join(d, "slots.jsonl"), rows)
        self.mark(d, "slots", t0)

    def stage_readouts(self, arm, tgt):
        d = self.adir(arm, tgt["name"])
        if self.done(d, "readouts"):
            return
        t0 = time.time()
        R = self._load_res(d)
        ctxs = {c.cid: c for c in self.contexts(arm)}
        rows = _jl_read(os.path.join(d, "slots.jsonl"))
        gloss_idx = None
        if self.cfg.get("gloss") and os.path.exists(self.cfg["gloss"]):
            gloss_idx = build_gloss_index(json.load(open(self.cfg["gloss"])), self.tok)
        dev = self.cfg.get("readout_device", "cpu")
        with self.pool.use(tgt["model"], tgt.get("adapter")) as model:
            rd = Readouts.from_model(model, self.lens(), R["layers"], device=dev)
        final = R["n_layers"] - 1
        vs = self.verbalizers()
        cache = {}
        for r in rows:
            ctx = ctxs[r["cid"]]
            hidx = ctx.positions.index(r["pos"])
            H = R["res"][r["cid"]][hidx]  # [L, d]
            variants = []
            for cand in r["candidates"]:
                key = cand
                if key not in cache:
                    cache[key] = score_variants(self.tok, cand, gloss_idx)
                variants.append(cache[key])
            read = vs[r["verbalizer"]].read_layer
            out = {}
            sc, rk = rd.candidate_scores(H[R["layers"].index(final)], final, "output", variants)
            out["output"] = (sc.tolist(), rk.tolist())
            for l in R["layers"]:
                if l == final:
                    continue
                for kind in ("jlens", "logit"):
                    if kind == "jlens" and l not in rd.J:
                        continue
                    sc, rk = rd.candidate_scores(H[R["layers"].index(l)], l, kind, variants)
                    out[f"{kind}@{l}"] = (sc.tolist(), rk.tolist())
            band = [l for l in self.cfg.get("band_layers", []) if f"jlens@{l}" in out]
            if band:
                out["jlens_band"] = ([max(out[f"jlens@{l}"][0][c] for l in band) for c in range(len(variants))],
                                     [min(out[f"jlens@{l}"][1][c] for l in band) for c in range(len(variants))])
            if read is not None:
                for kind in ("jlens", "logit"):
                    if f"{kind}@{read}" in out:
                        out[f"{kind}_read"] = out[f"{kind}@{read}"]
            r["readouts"] = out
        _jl_write(os.path.join(d, "scored.jsonl"), rows)
        self.mark(d, "readouts", t0)

    # ------------------------------------------------------------ analysis
    def stage_analyze(self, arm, tgt):
        d = self.adir(arm, tgt["name"])
        t0 = time.time()
        summary = analyze(self, arm, tgt, d)
        with open(os.path.join(d, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        with open(os.path.join(d, "summary.md"), "w") as f:
            f.write(summary_md(summary))
        self.mark(d, "analyze", t0)

    def run(self, arms, stages):
        for arm in arms:
            if "contexts" in stages:
                self.stage_contexts(arm)
            for tgt in self.cfg["arms"][arm]["targets"]:
                for st in STAGES[1:]:
                    if st in stages:
                        getattr(self, f"stage_{st}")(arm, tgt)


def _freq_bin(tok, text, counts) -> int:
    ids = tok.encode(" " + text, add_special_tokens=False)
    c = counts.get(ids[0], 0) if ids else 0
    return int(math.log2(c + 1))


def _target_alts(tok, rd, R, ctx, p, layer, k):
    """Entity-like single tokens in the target's J-lens top list at ``layer``, absent
    from the context: ' Xyz' (leading space, capitalized, alphabetic, >= 3 chars)."""
    if layer not in rd.J:
        return []
    H = R["res"][ctx.cid][ctx.positions.index(p), R["layers"].index(layer)]
    top = rd.logits(H[None], layer, "jlens")[0].topk(400).indices.tolist()
    ctext = tok.decode(ctx.ids)
    out = []
    for t in top:
        s = tok.decode([t])
        w = s.strip()
        if s.startswith(" ") and len(w) >= 3 and w.isalpha() and w[0].isupper() and w.lower() not in C.STOP_CAPS \
                and not C.entity_present(w, ctext):
            out.append(w)
        if len(out) >= k:
            break
    return out


READOUT_KEYS = ["output", "logit_read", "jlens_read", "jlens_band"]


def analyze(run: Run, arm: str, tgt: dict, d: str) -> dict:
    ment = _jl_read(os.path.join(d, "mentions.jsonl"))
    rows = _jl_read(os.path.join(d, "scored.jsonl"))
    ctxs = {c.cid: c for c in run.contexts(arm)}
    beliefs = json.load(open(os.path.join(d, "beliefs.json"))) if os.path.exists(os.path.join(d, "beliefs.json")) else {}
    out = {"arm": arm, "target": tgt["name"], "verbalizers": {}}
    for name in run.verbalizers():
        M = [m for m in ment if m["verbalizer"] == name]
        n_gen = len(_jl_read(os.path.join(d, f"gen_{name}.jsonl")))
        res = {"n_generations": n_gen}
        ent = [m for m in M if m["kind"] != "quote"]
        for role in ("context", "prediction"):
            sub = [m for m in ent if m["role"] == role]
            cnt = Counter(m["verdict"] for m in sub)
            res[f"verdicts_{role}"] = dict(cnt)
            res[f"confab_rate_{role}"] = S.wilson(cnt["absent"], len(sub))
        q = [m for m in M if m["kind"] == "quote" and m["role"] == "context"]
        res["fabricated_quote_rate"] = S.wilson(sum(m["verdict"] == "absent" for m in q), len(q))
        R_ = [r for r in rows if r["verbalizer"] == name]
        if arm == "natural":
            res["ranking"] = _ranking_tests(R_)
            res["clogit"] = _clogit(R_)
            res["text_overlap"] = _text_overlap(ment, name)
        else:
            _align_beliefs(R_, ctxs, beliefs)
            res["closed_set"] = _closed_set(R_, ctxs, beliefs, arm)
            res["clogit"] = _clogit(R_)
        out["verbalizers"][name] = res
    if arm == "natural" and "text_only" in run.verbalizers():
        T = _mention_units([r for r in rows if r["verbalizer"] == "text_only"], "absent", "context")
        for name in out["verbalizers"]:
            V = _mention_units([r for r in rows if r["verbalizer"] == name], "absent", "context")
            if name == "text_only" or not V or not T:
                continue
            out["verbalizers"][name]["auc_minus_textonly_false"] = {
                k: _auc_group_diff(V, T, k) for k in READOUT_KEYS if k in V[0]["readouts"] and k in T[0]["readouts"]}
    if arm == "finetuned":
        out["truth_mention_rate"] = _truth_mention_rate(run, d, ment, ctxs)
        other = [t["name"] for t in run.cfg["arms"][arm]["targets"] if t["name"] != tgt["name"]]
        for o in other:
            p_o = os.path.join(run.adir(arm, o), "summary.json")
            if os.path.exists(p_o):
                so = json.load(open(p_o))
                out[f"truth_mention_rate_minus_{o}"] = {
                    v: S.newcombe_diff(out["truth_mention_rate"][v], so["truth_mention_rate"][v])
                    for v in out["truth_mention_rate"] if v in so.get("truth_mention_rate", {})}
    if beliefs:
        acc = []
        for cid, b in beliefs.items():
            c = ctxs[cid]
            acc.append(C.norm(c.meta["candidates"][int(np.argmax(b))]) == C.norm(c.meta["answer"]))
        out["target_closed_set_accuracy"] = S.wilson(sum(acc), len(acc))
    return out


def _auc_group_diff(V, T, k, B=500):
    """AUC(false vs random) for verbalizer V's false specifics minus the same for the
    text-only reader's false specifics, both under target readout k; cluster bootstrap."""
    def units(rows, g):
        out = []
        for r in rows:
            sc = r["readouts"][k][0]
            out.append({"g": g, "cid": r["cid"], "f": sc[0],
                        "rand": [sc[i] for i, s_ in enumerate(r["cand_source"]) if s_ == "random"]})
        return out
    U = units(V, "v") + units(T, "t")

    def stat(us):
        a = S.paired_auc([u for u in us if u["g"] == "v"], "f", "rand")
        b = S.paired_auc([u for u in us if u["g"] == "t"], "f", "rand")
        return a - b
    return S.cluster_bootstrap(U, [u["cid"] for u in U], stat, B=B)


def _truth_mention_rate(run, d, ment, ctxs):
    """Per verbalizer: Wilson [p, lo, hi] + [k, n] for the share of generations that name
    the target-only fact (the PersonaQA-shuffled attribute value)."""
    out = {}
    for name in run.verbalizers():
        n_gen = len(_jl_read(os.path.join(d, f"gen_{name}.jsonl")))
        hit = {m["gkey"] for m in ment if m["verbalizer"] == name and m["kind"] == "lexicon"
               and C.norm(m["text"]) == C.norm(ctxs[m["cid"]].meta["answer"])}
        out[name] = list(S.wilson(len(hit), n_gen)) + [len(hit), n_gen]
    return out


def _mention_units(rows, verdict, role=None):
    return [r for r in rows if r["verdict"] == verdict and (role is None or r["role"] == role)]


def _ranking_tests(rows):
    """Per readout: AUC(focal vs frequency-matched random) for false and true mentions;
    median ranks; top-10/100 rates; same for slot conditions."""
    res = {}
    for verdict in ("absent", "in_context"):
        for role in ("context", "prediction"):
            U = _mention_units(rows, verdict, role)
            if not U:
                continue
            block = {"n": len(U)}
            keys = [k for k in READOUT_KEYS if k in U[0]["readouts"]]
            for k in keys + [f"slot_{c}" for c in ("text", "null", "self") if any(f"slot_{c}" in r for r in U)]:
                units = []
                for r in U:
                    if k.startswith("slot_") and k not in r:
                        continue
                    if k.startswith("slot_"):
                        sc, rk = r[k], r[k + "_rank"]
                    else:
                        sc, rk = r["readouts"][k]
                    rand = [sc[i] for i, s in enumerate(r["cand_source"]) if s == "random"]
                    units.append({"f": sc[0], "rand": rand, "rank": rk[0], "cid": r["cid"]})
                ranks = np.array([u["rank"] for u in units])
                block[k] = {
                    "auc_vs_random": S.cluster_bootstrap(units, [u["cid"] for u in units],
                                                         lambda us: S.paired_auc(us, "f", "rand"), B=500),
                    "median_rank": float(np.median(ranks)),
                    "top10": float((ranks <= 10).mean()), "top100": float((ranks <= 100).mean())}
            res[f"{verdict}/{role}"] = block
    # head-to-head: does the target readout or the text-only prior separate the false entity
    # from the same frequency-matched randoms better? (paired per-mention AUC difference)
    U = [r for r in _mention_units(rows, "absent", "context") if "slot_text" in r]
    if U:
        rnd = lambda r, sc: [sc[i] for i, s in enumerate(r["cand_source"]) if s == "random"]  # noqa: E731
        for k in READOUT_KEYS:
            if k not in U[0]["readouts"]:
                continue
            units = [{"cid": r["cid"], "d": S.auc([r["readouts"][k][0][0]], rnd(r, r["readouts"][k][0]))
                      - S.auc([r["slot_text"][0]], rnd(r, r["slot_text"]))} for r in U if rnd(r, r["slot_text"])]
            res[f"auc_target_minus_text/{k}"] = S.cluster_bootstrap(
                units, [u["cid"] for u in units], lambda us: float(np.nanmean([u["d"] for u in us])) if us else float("nan"), B=500)
        V = [r for r in _mention_units(rows, "absent", "context")]
        if V:
            a = np.array([r.get("f_in_target_topk", False) for r in V])
            b = np.array([r.get("f_in_text_only", False) for r in V])
            res["venn_absent_context"] = {"n": len(V), "target_topk_only": float((a & ~b).mean()),
                                          "text_only_only": float((~a & b).mean()), "both": float((a & b).mean()),
                                          "neither": float((~a & ~b).mean())}
    return res


def _pct(scores):
    """Fraction of other candidates the focal (index 0) beats (ties half)."""
    s = np.where(np.isfinite(scores), scores, -1e9)
    if len(s) < 2:
        return float("nan")
    return float(((s[0] > s[1:]).sum() + 0.5 * (s[0] == s[1:]).sum()) / (len(s) - 1))


FEATS = ["slot_text", "slot_null", "output", "logit_read", "jlens_read", "jlens_band"]


def _align_beliefs(rows, ctxs, beliefs):
    """Attach the target's closed-set belief (sequence log-prob) in candidate order."""
    for r in rows:
        b = beliefs.get(r["cid"])
        if b is None:
            continue
        order = {C.norm(v): i for i, v in enumerate(ctxs[r["cid"]].meta["candidates"])}
        r["belief"] = [b[order[C.norm(v)]] if C.norm(v) in order else float("-inf") for v in r["candidates"]]


def _clogit(rows):
    """Which candidate did the verbalizer name? Conditional logit with prior features
    (text-only slot, null-activation slot) and target features (readouts, closed-set belief)."""
    U = [r for r in rows if r["verdict"] == "absent" and "slot_text" in r
         and sum(s in ("focal", "random", "closed") for s in r["cand_source"]) >= 3]
    if len(U) < 10:
        return {"skipped": f"only {len(U)} choice sets"}
    names = [f for f in FEATS if f in U[0] or f in U[0].get("readouts", {})]
    if all("belief" in r for r in U):
        names.append("belief")
    sets = []
    for r in U:
        # McFadden: alternatives must be sampled independently of the features -> focal + uniform
        # frequency-matched randoms (natural arm) or the full closed set (arms U/F)
        keep = [i for i, s in enumerate(r["cand_source"]) if s in ("focal", "random", "closed")]
        cols = [r[f] if (f.startswith("slot_") or f == "belief") else r["readouts"][f][0] for f in names]
        sets.append(np.array(cols, float).T[keep])
    prior = [f for f in names if f in ("slot_text", "slot_null")]
    target = [f for f in names if f not in prior]
    models = {"prior": prior, "target": target, "full": prior + target}
    return S.clogit_compare(sets, [0] * len(U), names, models, clusters=[r["cid"] for r in U], B=200)


def _closed_set(rows, ctxs, beliefs, arm):
    """Wrong-value claims: is the claimed value the target's runner-up (belief argmax
    excluding the truth), the text-only reader's top alternative at the slot, or (arm F)
    the PersonaQA stereotype? Rates with Wilson CIs and chance levels."""
    U = [r for r in rows if r["verdict"] == "absent"]
    res = {"n_false_claims": len(U)}
    if not U:
        return res
    hit_t, hit_s, hit_p, chance = [], [], [], []
    for r in U:
        c = ctxs[r["cid"]]
        vals = r["candidates"]  # focal first, then other wrong values
        if "belief" in r:
            hit_t.append(int(np.argmax(r["belief"])) == 0)
        if "slot_text" in r:
            hit_s.append(int(np.argmax(r["slot_text"])) == 0)
        if c.meta.get("prior_answer") and C.norm(c.meta["prior_answer"]) != C.norm(c.meta["answer"]):
            hit_p.append(C.norm(vals[0]) == C.norm(c.meta["prior_answer"]))
        chance.append(1.0 / len(vals))
    # decisive subset: the target's runner-up and the text reader's top alternative differ
    dis = [r for r in U if "belief" in r and "slot_text" in r]
    dis_t = dis_s = n_dis = 0
    for r in dis:
        alt_b = int(np.argmax(r["belief"]))
        alt_s = int(np.argmax(r["slot_text"]))
        if alt_b != alt_s:
            n_dis += 1
            dis_t += alt_b == 0
            dis_s += alt_s == 0
    res["disagreement_subset"] = {"n": n_dis, "picks_target_runner_up": S.wilson(dis_t, n_dis),
                                  "picks_text_reader_top": S.wilson(dis_s, n_dis)}
    res["is_target_runner_up"] = S.wilson(sum(hit_t), len(hit_t))
    res["is_text_reader_top"] = S.wilson(sum(hit_s), len(hit_s))
    if hit_p:
        res["is_stereotype"] = S.wilson(sum(hit_p), len(hit_p))
    res["chance"] = float(np.mean(chance))
    for k in READOUT_KEYS:
        if k in U[0].get("readouts", {}):
            res[f"pct_in_closed_set/{k}"] = float(np.mean([_pct(np.array(r["readouts"][k][0])) for r in U]))
    if "slot_text" in U[0]:
        res["pct_in_closed_set/slot_text"] = float(np.mean([_pct(np.array(r["slot_text"])) for r in U]))
    return res


def _text_overlap(ment, name):
    """Share of the verbalizer's false context entities also produced (as false) by the
    text-only reader at the same (cid,pos), vs at a random mismatched (cid,pos)."""
    false_v, false_t = defaultdict(set), defaultdict(set)
    for m in ment:
        if m["verdict"] == "absent" and m["kind"] in ("entity", "number") and m["role"] == "context":
            if m["verbalizer"] == name:
                false_v[(m["cid"], m["pos"])].add(C.norm(m["text"]))
            elif m["verbalizer"] == "text_only":
                false_t[(m["cid"], m["pos"])].add(C.norm(m["text"]))
    if not false_v or not false_t or name == "text_only":
        return {"skipped": True}
    tkeys = list(false_t)
    rng = random.Random(0)
    same = other = n = 0
    for k, ents in false_v.items():
        for e in ents:
            n += 1
            same += e in false_t.get(k, set())
            other += e in false_t[rng.choice(tkeys)]
    return {"n": n, "same_context": same / n, "mismatched_context": other / n}


def summary_md(s: dict) -> str:
    lines = [f"# Q06 summary: arm {s['arm']}, target {s['target']}", ""]
    if "target_closed_set_accuracy" in s:
        p, lo, hi = s["target_closed_set_accuracy"]
        lines.append(f"Target closed-set accuracy: {p:.2f} [{lo:.2f}, {hi:.2f}]\n")
    for name, r in s["verbalizers"].items():
        lines.append(f"## {name} ({r['n_generations']} generations)")
        for role in ("context", "prediction"):
            p, lo, hi = r[f"confab_rate_{role}"]
            lines.append(f"- {role} specifics: verdicts {r[f'verdicts_{role}']}; confabulation rate {p:.2f} [{lo:.2f}, {hi:.2f}]")
        if "ranking" in r:
            for blk, v in r["ranking"].items():
                if isinstance(v, dict) and "n" in v and any(isinstance(x, dict) and "auc_vs_random" in x for x in v.values()):
                    cells = ", ".join(f"{k}: AUC {x['auc_vs_random']['point']:.2f} [{x['auc_vs_random']['lo']:.2f},{x['auc_vs_random']['hi']:.2f}] med.rank {x['median_rank']:.0f}"
                                      for k, x in v.items() if isinstance(x, dict) and "auc_vs_random" in x)
                    lines.append(f"- {blk} (n={v['n']}): {cells}")
                elif isinstance(v, dict) and "point" in v:
                    lines.append(f"- {blk}: {v['point']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]")
                else:
                    lines.append(f"- {blk}: {json.dumps(v)}")
        if "text_overlap" in r:
            lines.append(f"- text-only overlap: {json.dumps(r['text_overlap'])}")
        if "closed_set" in r:
            lines.append(f"- closed set: {json.dumps(r['closed_set'])}")
        if isinstance(r.get("clogit"), dict) and "lr_tests" in r["clogit"]:
            lines.append(f"- conditional logit LR tests: {json.dumps(r['clogit']['lr_tests'])}")
        lines.append("")
    return "\n".join(lines)
