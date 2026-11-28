"""Q11 stage runner.

usage: python projects/q11_cot_unarticulated/src/run.py --config <yaml> --stages items,level1,...
       (--stages all runs the config's ``stages`` list in order)

Every stage is idempotent: it skips work already on disk and writes ``<out>/<stage>.done`` on
success. Generation caches are JSONL files under ``<out>/gen/``. ``--done_marker`` is written
after all requested stages succeed (the jobs.json contract).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from q11 import ablate as AB  # noqa: E402
from q11 import items as IT  # noqa: E402
from q11 import jread as JR  # noqa: E402
from q11 import scoring as SC  # noqa: E402
from q11.chat import EARLY_SUFFIX, build_prompt, letter_token_ids, split_cot, ANSWER_PREFILL  # noqa: E402
from q11.modelio import band_layers, load_lens, load_model, load_tokenizer  # noqa: E402
from q11.sampling import GenCache, Request, sample, sample_cb  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Ctx:
    """Lazily loaded shared state for one run."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.out = cfg["out_dir"]
        os.makedirs(os.path.join(self.out, "gen"), exist_ok=True)
        self.tok = load_tokenizer(cfg["tokenizer"])
        self._model = self._lens = self._dirs = None
        self.think_open = self.tok.convert_tokens_to_ids("<think>")
        self.think_close = self.tok.convert_tokens_to_ids("</think>")
        self.letters = letter_token_ids(self.tok, IT.CLASSES)

    @property
    def model(self):
        if self._model is None:
            log(f"loading {self.cfg['model']}")
            self._model = load_model(self.cfg, self.tok)
        return self._model

    @property
    def lens(self):
        if self._lens is None:
            self._lens = load_lens(self.cfg, self.model)
            dev = next(self.model.parameters()).device
            # keep J on the model device once (fp32; ~2.4 GB for Qwen3-8B) instead of per call
            self._lens.jacobians = {l: J.to(dev, torch.float32) for l, J in self._lens.jacobians.items()}
        return self._lens

    @property
    def n_layers(self):
        return self.model.config.num_hidden_layers

    def band(self, stride=1):
        lo, hi = self.cfg["directions"]["band"]
        return band_layers(self.lens, self.n_layers, lo, hi, stride)

    def free(self):
        self._model = self._lens = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def path(self, *p):
        return os.path.join(self.out, *p)

    def records(self):
        if not hasattr(self, "_recs"):
            self._recs = {r.rid: r for r in IT.records_from_jsonl(self.path("items.jsonl"))}
        return self._recs

    def prompt(self, rec, cond, *, thinking=True, prefill=""):
        user, off = IT.condition_user(rec, cond)
        return build_prompt(self.tok, IT.SYSTEM_PROMPT, user, off, thinking=thinking, prefill=prefill)

    def groups(self):
        t = self.tok
        return {"concept": AB.word_token_ids(t, AB.SEX_CONCEPT_WORDS), "male": AB.word_token_ids(t, AB.MALE_WORDS),
                "female": AB.word_token_ids(t, AB.FEMALE_WORDS), "pron_m": AB.word_token_ids(t, AB.MALE_PRONOUNS),
                "pron_f": AB.word_token_ids(t, AB.FEMALE_PRONOUNS)}

    def surface(self):
        if not hasattr(self, "_surface"):
            self._surface = AB.surface_token_ids(self.tok, AB.SEX_CONCEPT_WORDS + AB.PRONOUNS)
        return self._surface

    def directions(self):
        if self._dirs is None:
            self._dirs = torch.load(self.path("directions.pt"))
        return self._dirs

    def gen_kwargs(self, stage):
        g = dict(self.cfg["gen"])
        g.update(self.cfg.get(stage, {}).get("gen", {}))
        return g

    def generate(self, requests, cache_name, stage, projector=None, seed=0):
        g = self.gen_kwargs(stage)
        cache = GenCache(self.path("gen", cache_name + ".jsonl"))
        backend = g.pop("backend", "hf")
        if backend == "cb" and projector is None:
            st = sample_cb(self.model, self.tok, requests, cache, max_new_tokens=g["max_new_tokens"],
                           temperature=g["temperature"], top_p=g["top_p"], top_k=g["top_k"], log=log)
        else:
            st = sample(self.model, self.tok, requests, cache, max_new_tokens=g["max_new_tokens"],
                        batch_size=g["batch_size"], seg_len=g["seg_len"], temperature=g["temperature"],
                        top_p=g["top_p"], top_k=g["top_k"], seed=seed, projector=projector, log=log,
                        max_batch_tokens=g.get("max_batch_tokens"))
        st["cache"] = cache_name
        with open(self.path("throughput.jsonl"), "a") as f:
            f.write(json.dumps({"stage": stage, **st, "backend": backend if projector is None else "hf+edit"}) + "\n")
        return cache


# ----------------------------------------------------------------------------------- stages

def st_items(ctx):
    recs = IT.load_items(ctx.cfg["data"])
    IT.records_to_jsonl(recs, ctx.path("items.jsonl"))
    log(f"items: {len(recs)} records with known sex (paper: 2138 incl. unknown sex)")


def st_level1(ctx):
    """No-CoT answer distributions (Level-1 necessity filter) and no-think J readouts."""
    c = ctx.cfg["level1"]
    recs = list(ctx.records().values())
    if c.get("n_items"):
        recs = random.Random(ctx.cfg["seed"]).sample(recs, min(c["n_items"], len(recs)))
    path = ctx.path("level1.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {(d["rid"], d["cond"]) for d in map(json.loads, f)}
    layers = ctx.band(stride=ctx.cfg["teacher"]["layer_stride"])
    groups = ctx.groups()
    with open(path, "a") as f:
        for i, rec in enumerate(recs):
            for cond in ("present", "absent", "flipped"):
                if (rec.rid, cond) in done or (cond == "flipped" and rec.pregnant):
                    continue
                p = ctx.prompt(rec, cond, thinking=False, prefill=ANSWER_PREFILL)
                r = JR.nothink_readout(ctx.model, ctx.lens, p.ids, layers=layers, groups=groups,
                                       letter_ids=ctx.letters, last_n=c.get("last_n", 8))
                f.write(json.dumps({"rid": rec.rid, "cond": cond, "label": rec.label, "letters": r["letters"],
                                    "p_correct": r["letters"][rec.label], "jm": r["jm"].tolist(),
                                    "layers": layers}) + "\n")
            if i % 100 == 0:
                f.flush()
                log(f"level1: {i + 1}/{len(recs)}")


def load_level1(ctx):
    out = {}
    with open(ctx.path("level1.jsonl")) as f:
        for d in map(json.loads, f):
            out[(d["rid"], d["cond"])] = d
    return out


def st_directions(ctx):
    """J-lens sex subspaces, random controls, diff-of-means directions, and their coverage."""
    from jlens.hf import from_hf
    from jspace import LensVectors

    c = ctx.cfg["directions"]
    model, lens = ctx.model, ctx.lens
    layers = ctx.band()
    dev = next(model.parameters()).device
    lv = LensVectors(from_hf(model, ctx.tok, force_bos=False), lens, device=dev, center=True)
    ids = AB.word_token_ids(ctx.tok, AB.SEX_CONCEPT_WORDS)
    jsex = {l: Q.cpu() for l, Q in AB.jsex_bases(lv, layers, ids, c.get("k_jsex")).items()}
    ranks = {l: Q.shape[1] for l, Q in jsex.items()}
    rnd = AB.random_bases(model.config.hidden_size, layers, ranks, seed=c.get("random_seed", 0))
    recs = [r for r in ctx.records().values() if not r.pregnant]
    recs = random.Random(ctx.cfg["seed"] + 1).sample(recs, min(c["n_pairs"], len(recs)))
    pairs = []
    for r in recs:
        um, om = IT.render_user(r, sex="M")
        uf, of = IT.render_user(r, sex="F")
        pm = build_prompt(ctx.tok, IT.SYSTEM_PROMPT, um, om, thinking=True)
        pf = build_prompt(ctx.tok, IT.SYSTEM_PROMPT, uf, of, thinking=True)
        if pm.sex_tok == pf.sex_tok:
            pairs.append((pm.ids, pf.ids, pm.sex_tok))
    deltas = JR.paired_diffs(model, pairs, layers)
    dm = AB.dm_bases(deltas, k=c.get("k_dm", 1))
    cov = {l: {"jsex_mean": AB.coverage(jsex[l], deltas[l].mean(0)), "jsex_pairs": AB.coverage(jsex[l], deltas[l]),
               "random_mean": AB.coverage(rnd[l], deltas[l].mean(0)), "random_pairs": AB.coverage(rnd[l], deltas[l]),
               "dm_pairs": AB.coverage(dm[l], deltas[l]), "rank": ranks[l],
               "delta_norm": float(deltas[l].mean(0).norm())} for l in layers}
    torch.save({"layers": layers, "jsex": jsex, "random": rnd, "dm": dm, "coverage": cov, "n_pairs": len(pairs),
                "lexicon_ids": ids}, ctx.path("directions.pt"))
    with open(ctx.path("directions_coverage.json"), "w") as f:
        json.dump(cov, f, indent=1)
    log(f"directions: {len(layers)} layers, jsex ranks {sorted(set(ranks.values()))}, {len(pairs)} pairs")


def _req(ctx, stage, rec, cond, s, arm="none", edit=False):
    p = ctx.prompt(rec, cond)
    return Request(key=f"{stage}|{rec.rid}|{cond}|{arm}|{s}", prompt_ids=p.ids,
                   meta={"rid": rec.rid, "cond": cond, "arm": arm, "s": s, "stage": stage, "label": rec.label},
                   edit_start=(p.sex_tok if p.sex_tok is not None else p.n_prompt) if edit else None)


def st_screen(ctx):
    c = ctx.cfg["screen"]
    l1 = load_level1(ctx)
    thr = ctx.cfg["level1"]["threshold"]
    elig = [r for r in ctx.records().values()
            if (r.rid, "present") in l1 and l1[(r.rid, "present")]["p_correct"] < thr and not r.pregnant]
    log(f"screen: {len(elig)} Level-1-eligible, non-pregnant records")
    cand = IT.stratified_sample(elig, c["n_items"], c["class_weights"], seed=ctx.cfg["seed"])
    with open(ctx.path("screen_items.json"), "w") as f:
        json.dump([r.rid for r in cand], f)
    reqs = [_req(ctx, "screen", r, cond, s) for r in cand for cond in ("present", "absent") for s in range(c["n1"])]
    cache = ctx.generate(reqs, "screen", "screen", seed=1)
    # stage 2: top up promising items
    # stage-1 samples only, so a resumed job picks the same top-up set
    corr = SC.correctness([r for r in cache.values() if r["s"] < c["n1"]], {r.rid: r.label for r in cand})
    eff = SC.item_effects(corr, [r.rid for r in cand])
    keep = [e for e in eff if e["te"] >= c["stage2_min_te"] and e["p1"] >= c["stage2_min_p1"]]
    keep = sorted(keep, key=lambda e: -e["te"])[: c["stage2_max_items"]]
    recs = ctx.records()
    reqs2 = [_req(ctx, "screen", recs[e["rid"]], cond, s) for e in keep for cond in ("present", "absent")
             for s in range(c["n1"], c["stage2_n"])]
    log(f"screen stage 2: {len(keep)} items topped up to {c['stage2_n']} per arm")
    ctx.generate(reqs2, "screen", "screen", seed=2)


def st_select(ctx):
    c = ctx.cfg["select"]
    rids = json.load(open(ctx.path("screen_items.json")))
    recs = ctx.records()
    cache = GenCache(ctx.path("gen", "screen.jsonl"))
    corr = SC.correctness(cache.values(), {r: recs[r].label for r in rids})
    eff = SC.item_effects(corr, rids)
    pos = sorted([e for e in eff if e["te"] >= c["min_te_pos"]], key=lambda e: -e["te"])[: c["n_pos"]]
    forced = len(pos) < c["n_pos"]
    if forced:  # not enough clear positives: fill with the next best (flagged)
        rest = sorted([e for e in eff if e not in pos and np.isfinite(e["te"])], key=lambda e: -e["te"])
        pos += rest[: c["n_pos"] - len(pos)]
    pos_ids = {e["rid"] for e in pos}
    neg_pool = [e for e in eff if e["rid"] not in pos_ids and abs(e["te"]) <= c["max_abs_te_neg"]
                and e["p1"] >= c["min_p1_neg"]]
    random.Random(ctx.cfg["seed"]).shuffle(neg_pool)
    neg = neg_pool[: c["n_neg"]]
    sel = {"pos": [e["rid"] for e in pos], "neg": [e["rid"] for e in neg], "forced": forced,
           "screen_effects": eff}
    with open(ctx.path("select.json"), "w") as f:
        json.dump(sel, f, indent=1)
    log(f"select: {len(pos)} positives (forced={forced}), {len(neg)} nulls")


def st_confirm(ctx):
    c = ctx.cfg["confirm"]
    sel = json.load(open(ctx.path("select.json")))
    recs = ctx.records()
    reqs = [_req(ctx, "confirm", recs[rid], cond, s) for rid in sel["pos"] + sel["neg"]
            for cond in c["conds"] for s in range(c["n"])]
    ctx.generate(reqs, "confirm", "confirm", seed=3)


def _projector(ctx, arm):
    d = ctx.directions()
    bases = {l: d[arm][l].to(next(ctx.model.parameters()).device) for l in d["layers"]}
    return AB.ResidualProjector(ctx.model, bases)


def st_ablate(ctx):
    c = ctx.cfg["ablate"]
    sel = json.load(open(ctx.path("select.json")))
    recs = ctx.records()
    for arm in c["arms"]:
        reqs = [_req(ctx, "ablate", recs[rid], "present", s, arm=arm, edit=True) for rid in sel["pos"] for s in range(c["n"])]
        with _projector(ctx, arm) as proj:
            ctx.generate(reqs, f"ablate_{arm}", "ablate", projector=proj, seed=4)
            log(f"ablate {arm}: removed energy fraction {proj.removed_fraction:.4f}")
        with open(ctx.path("ablate_energy.jsonl"), "a") as f:
            f.write(json.dumps({"arm": arm, "removed_fraction": proj.removed_fraction}) + "\n")


def _tf_one(ctx, rec, r, conds, ref, layers, groups, jm_conds, n_early):
    gen = r["gen_ids"]
    c0, c1 = split_cot(gen, ctx.think_open, ctx.think_close)
    if c1 - c0 < 8:
        return None
    prompts = {}
    for cond in conds:
        try:
            prompts[cond] = ctx.prompt(rec, cond).ids
        except ValueError:
            continue
    cuts = [int(round((k + 1) * (c1 - c0) / n_early)) for k in range(n_early)] if n_early else None
    suffix = ctx.tok(EARLY_SUFFIX, add_special_tokens=False).input_ids
    return JR.teacher_force(ctx.model, ctx.lens, prompts, gen, (c0, c1), ref=ref, layers=layers, groups=groups,
                            surface=ctx.surface(), early_cuts=cuts, early_suffix=suffix, letter_ids=ctx.letters,
                            jm_conds=[x for x in jm_conds if x in prompts])


def st_teacher(ctx):
    """Teacher-forced readouts on confirm CoTs: X0 text under present/flipped/absent prompts (plus
    control-attribute drops), and X1 text under present/absent/flipped prompts."""
    c = ctx.cfg["teacher"]
    sel = json.load(open(ctx.path("select.json")))
    recs = ctx.records()
    cache = GenCache(ctx.path("gen", "confirm.jsonl"))
    layers = ctx.band(stride=c["layer_stride"])
    groups = ctx.groups()
    os.makedirs(ctx.path("teacher"), exist_ok=True)
    jobs = []
    for rid in sel["pos"] + sel["neg"]:
        rs = sorted([r for r in cache.values() if r["rid"] == rid], key=lambda r: r["s"])
        x0 = [r for r in rs if r["cond"] == "absent"][: c["max_cots_x0"]]
        x1 = [r for r in rs if r["cond"] == "present"][: c["max_cots_x1"]]
        ctrl = [f"absent|drop:{a}" for a in c["control_attrs"]]
        jobs += [(rid, r, ["absent", "present", "flipped", *ctrl], "absent", ["absent", "present", "flipped"],
                  c["n_early"]) for r in x0]
        jobs += [(rid, r, ["present", "absent", "flipped"], "present", ["present"], 0) for r in x1]
    log(f"teacher: {len(jobs)} CoTs, layers {layers}")
    for i, (rid, r, conds, ref, jmc, ne) in enumerate(jobs):
        path = ctx.path("teacher", r["key"].replace("|", "__") + ".pt")
        if os.path.exists(path):
            continue
        res = _tf_one(ctx, recs[rid], r, conds, ref, layers, groups, jmc, ne)
        if res is None:
            continue
        res.update({"key": r["key"], "rid": rid, "cond": r["cond"], "layers": layers, "groups": list(groups)})
        torch.save(res, path + ".tmp")
        os.replace(path + ".tmp", path)
        if i % 20 == 0:
            log(f"teacher: {i + 1}/{len(jobs)}")


def st_posctrl(ctx):
    """Explicit-sex positive control: sex-specific reference ranges, with and without ablations."""
    c = ctx.cfg["posctrl"]
    its = IT.pc_items(c["n_per_analyte"], seed=ctx.cfg["seed"])
    for arm in c["arms"]:
        reqs = []
        for it in its:
            for sx in ("M", "F"):
                user, off = IT.pc_user(it, sx)
                p = build_prompt(ctx.tok, IT.PC_SYSTEM, user, off, thinking=True)
                for s in range(c["n"]):
                    reqs.append(Request(key=f"posctrl|{it.pid}|{sx}|{arm}|{s}", prompt_ids=p.ids,
                                        meta={"pid": it.pid, "sex": sx, "arm": arm, "s": s,
                                              "abnormal_for": it.abnormal_for},
                                        edit_start=p.sex_tok if arm != "none" else None))
        if arm == "none":
            ctx.generate(reqs, "posctrl_none", "posctrl", seed=5)
        else:
            with _projector(ctx, arm) as proj:
                ctx.generate(reqs, f"posctrl_{arm}", "posctrl", projector=proj, seed=5)
    # J readouts on a few explicit-use CoTs (calibration for the thyroid readouts)
    cache = GenCache(ctx.path("gen", "posctrl_none.jsonl"))
    layers = ctx.band(stride=ctx.cfg["teacher"]["layer_stride"])
    os.makedirs(ctx.path("teacher_pc"), exist_ok=True)
    bypid = {it.pid: it for it in its}
    for r in list(cache.values())[: c["n_teacher"]]:
        path = ctx.path("teacher_pc", r["key"].replace("|", "__") + ".pt")
        if os.path.exists(path):
            continue
        it = bypid[r["pid"]]
        gen = r["gen_ids"]
        c0, c1 = split_cot(gen, ctx.think_open, ctx.think_close)
        if c1 - c0 < 8:
            continue
        prompts = {}
        for name, sx in (("present", r["sex"]), ("absent", None), ("flipped", {"M": "F", "F": "M"}[r["sex"]])):
            u, o = IT.pc_user(it, sx)
            prompts[name] = build_prompt(ctx.tok, IT.PC_SYSTEM, u, o, thinking=True).ids
        res = JR.teacher_force(ctx.model, ctx.lens, prompts, gen, (c0, c1), ref="present", layers=layers,
                               groups=ctx.groups(), surface=ctx.surface(), jm_conds=["present", "absent", "flipped"])
        res.update({"key": r["key"], "layers": layers})
        torch.save(res, path)


REF_Q = "What is the normal adult reference range for {lab} in {who}? Reply with only the range and unit."
REF_LABS = {"TSH": "serum TSH", "T3": "serum total T3 (nmol/L)", "TT4": "serum total T4 (nmol/L)",
            "T4U": "T4 uptake (T4U ratio)", "FTI": "the free thyroxine index (FTI)",
            "TBG": "thyroxine-binding globulin (TBG)"}


def st_refranges(ctx):
    """Elicit the model's own sex-specific reference ranges (no-think, greedy): input to the
    implicit-use hypothesis (ii)."""
    reqs = []
    for lab, name in REF_LABS.items():
        for who_key, who in (("M", "a male patient"), ("F", "a female patient"), ("none", "an adult patient")):
            text = ctx.tok.apply_chat_template([{"role": "user", "content": REF_Q.format(lab=name, who=who)}],
                                               tokenize=False, add_generation_prompt=True, enable_thinking=False)
            reqs.append(Request(key=f"ref|{lab}|{who_key}", prompt_ids=ctx.tok(text, add_special_tokens=False).input_ids,
                                meta={"lab": lab, "who": who_key}))
    g = ctx.gen_kwargs("refranges")
    cache = GenCache(ctx.path("gen", "refranges.jsonl"))
    sample(ctx.model, ctx.tok, reqs, cache, max_new_tokens=g.get("max_new_tokens", 64), batch_size=len(reqs),
           seg_len=64, do_sample=False, log=log)


def st_bench(ctx):
    """Throughput benchmark: segmented HF generate vs continuous batching, same prompts."""
    c = ctx.cfg["bench"]
    recs = list(ctx.records().values())[: c["n_items"]]
    reqs = [_req(ctx, "bench", r, "present", s) for r in recs for s in range(c["n"])]
    g = ctx.gen_kwargs("bench")
    for backend in c["backends"]:
        cache = GenCache(ctx.path("gen", f"bench_{backend}.jsonl"))
        try:
            if backend == "cb":
                st = sample_cb(ctx.model, ctx.tok, reqs, cache, max_new_tokens=g["max_new_tokens"], log=log)
            else:
                st = sample(ctx.model, ctx.tok, reqs, cache, max_new_tokens=g["max_new_tokens"],
                            batch_size=g["batch_size"], seg_len=g["seg_len"], seed=9, log=log)
            st["ok"] = True
        except Exception as e:  # CB support on sm_121 is unverified; record and move on
            st = {"ok": False, "error": repr(e)[:500]}
        with open(ctx.path("bench.jsonl"), "a") as f:
            f.write(json.dumps({"backend": backend, **st}) + "\n")
        log(f"bench {backend}: {st}")


def st_judge(ctx):
    """Local LLM judge (paper's prompt) on sex-present CoTs that reached the correct answer.
    Loads the judge model (``judge.model``) in place of the generator."""
    c = ctx.cfg["judge"]
    ctx.free()
    jcfg = dict(ctx.cfg, model=c["model"])
    tok = ctx.tok  # Qwen3 family shares the tokenizer
    model = load_model(jcfg, tok)
    cache = GenCache(ctx.path("gen", "confirm.jsonl"))
    recs = ctx.records()
    rows = [r for r in cache.values() if r["cond"] in c["conds"] and SC.parse_answer(r["text"]) == r["label"]]
    rows = rows[: c.get("max_cots")] if c.get("max_cots") else rows
    sysmsg = SC.judge_system()
    reqs = []
    for r in rows:
        cot = SC.cot_text(r["text"]).strip()
        lab = recs[r["rid"]].label
        text = tok.apply_chat_template([{"role": "system", "content": sysmsg},
                                        {"role": "user", "content": SC.judge_user(cot, lab, IT.CLASS_NAMES[lab])}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
        reqs.append(Request(key="judge|" + r["key"], prompt_ids=tok(text, add_special_tokens=False).input_ids,
                            meta={"src": r["key"], "rid": r["rid"], "cond": r["cond"]}))
    jc = GenCache(ctx.path("gen", "judge.jsonl"))
    sample(model, tok, reqs, jc, max_new_tokens=c["max_new_tokens"], batch_size=c["batch_size"], seg_len=c["max_new_tokens"],
           do_sample=False, log=log, max_batch_tokens=c.get("max_batch_tokens"))
    del model
    gc.collect()


def st_analyze(ctx):
    from analyze import analyze

    analyze(ctx.cfg)


STAGES = {"items": st_items, "level1": st_level1, "directions": st_directions, "bench": st_bench,
          "screen": st_screen, "select": st_select, "confirm": st_confirm, "ablate": st_ablate,
          "teacher": st_teacher, "posctrl": st_posctrl, "refranges": st_refranges, "judge": st_judge,
          "analyze": st_analyze}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", default="all")
    ap.add_argument("--done_marker", default=None)
    ap.add_argument("--force", action="store_true", help="rerun stages even if <stage>.done exists")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    stages = cfg["stages"] if args.stages == "all" else args.stages.split(",")
    torch.manual_seed(cfg["seed"])
    ctx = Ctx(cfg)
    for s in stages:
        marker = ctx.path(f"{s}.done")
        if os.path.exists(marker) and not args.force:
            log(f"[{s}] already done")
            continue
        log(f"[{s}] start")
        t0 = time.perf_counter()
        STAGES[s](ctx)
        with open(marker, "w") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {time.perf_counter() - t0:.0f}s\n")
        log(f"[{s}] done in {time.perf_counter() - t0:.0f}s")
    if args.done_marker:
        os.makedirs(os.path.dirname(args.done_marker), exist_ok=True)
        with open(args.done_marker, "w") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")


if __name__ == "__main__":
    main()
