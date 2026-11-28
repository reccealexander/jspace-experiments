"""Q08 stage runner: one config, the same code path for smoke and main.

usage (from ~/mechinterp):
  python projects/q08_distillation_depth/src/run.py --config <yaml> --stage <stage> [--arm A --seed S]

stages (in order; ``all`` runs every one of them, training all arms x seeds):
  data              prompt pools -> <out>/data/*.json
  teacher_rollouts  teacher T=1 samples for the train pool (SFT data) and the eval items
  lens_base         base-model lenses on prompt sets A and B (lens-noise floor)
  train             one arm x seed (--arm, --seed) -> <out>/runs/<arm>_s<seed>/
  eval              every checkpoint + references: output metrics, weights, fixed-frame per-layer
  select            KL-to-base matched checkpoints -> <out>/selection.json
  lens              refit lenses for selected checkpoints and references (prompt set A)
  analyze           own-frame lens geometry, Procrustes, readouts, grafting -> <out>/analysis/
  fingerprint       classifier + Qwen3 projection -> <out>/fingerprint.json
Each stage skips finished work and writes <out>/<stage>.DONE on success.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from q08 import data as D  # noqa: E402
from q08 import fingerprint as FP  # noqa: E402
from q08 import geometry as G  # noqa: E402
from q08 import graft as GR  # noqa: E402
from q08 import lensfit  # noqa: E402
from q08 import measures as M  # noqa: E402
from q08.opd import ArmConfig, Trainer  # noqa: E402
from q08.rollout import TokenBridge, generate  # noqa: E402

STAGES = ["data", "teacher_rollouts", "lens_base", "train", "eval", "select", "lens", "analyze", "fingerprint"]


# ---- helpers -----------------------------------------------------------------------------------

class Ctx:
    def __init__(self, cfg):
        import transformers
        self.cfg = cfg
        self.out = cfg["out_dir"]
        self.device = cfg.get("device", "cuda")
        self.tok = transformers.AutoTokenizer.from_pretrained(cfg["tokenizer"])
        self.bridge = TokenBridge.qwen_default(self.tok)
        self.eot = self.tok.convert_tokens_to_ids("<|endoftext|>")
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        os.makedirs(self.out, exist_ok=True)

    def p(self, *parts):
        return os.path.join(self.out, *parts)

    def done(self, stage):
        with open(self.p(f"{stage}.DONE"), "w") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))

    def items(self, name):
        with open(self.p("data", f"{name}.json")) as f:
            return [D.Item.from_json(d) for d in json.load(f)]

    def teacher_data(self, name):
        path = self.p("data", f"teacher_{name}.jsonl")
        out = {}
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    d = json.loads(line)
                    out[d["id"]] = d["response"]
        return out

    def load(self, path, dtype=torch.bfloat16):
        import transformers
        m = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=dtype, device_map=self.device)
        m.requires_grad_(False)
        return m.eval()

    def runs(self):
        return [f"{a}_s{s}" for a in self.cfg["arms"] for s in self.cfg["seeds"]]

    def arm_config(self, arm, seed):
        kw = dict(self.cfg.get("train", {}))
        kw.update({k: v for k, v in self.cfg["arms"][arm].items() if k != "init_path"})
        kw.setdefault("arm", arm)
        kw["seed"] = seed
        return ArmConfig(**kw)

    def ckpts(self, run):
        d = self.p("runs", run, "ckpt")
        if not os.path.isdir(d):
            return []
        return sorted(int(x.split("_")[1]) for x in os.listdir(d) if os.path.exists(os.path.join(d, x, "COMPLETE")))

    def ckpt_path(self, run, step):
        return self.p("runs", run, "ckpt", f"step_{step:05d}")

    def lens_prompts(self, which):
        lc = self.cfg["lens"]
        n = lc["n_prompts"]
        return lensfit.load_prompts(lc["prompts_file"], 0 if which == "A" else n, n)


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def jdump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(path + ".tmp", path)


def jload(path):
    with open(path) as f:
        return json.load(f)


def subjects(ctx):
    """All (base -> tuned) pairs known to the config: the arms' checkpoints share the
    student base. References are the released Qwen3 pairs."""
    cfg = ctx.cfg
    out = []
    for ref in cfg.get("references", []):
        base_lens = "base" if ref["base"] == cfg["student"] else f"{ref['name']}-base"
        out.append({"name": ref["name"], "base": ref["base"], "donor": ref["donor"], "base_lens": base_lens,
                    "group": "qwen3"})
    return out


# ---- stages ------------------------------------------------------------------------------------

def stage_data(ctx):
    dc = ctx.cfg["data"]
    if os.path.exists(ctx.p("data", "acc.json")):
        return
    train = D.build_pool(dc["mix"], dc["n_train"], "train", seed=0)
    ev = D.build_pool(dc["mix"], dc["n_eval_prompts"], "test", seed=1)
    acc = D.load_items("gsm8k", "test")
    import random
    random.Random(2).shuffle(acc)
    for name, items in [("train", train), ("eval", ev), ("acc", acc[: dc["n_acc"]])]:
        jdump([it.to_json() for it in items], ctx.p("data", f"{name}.json"))
    print(f"[data] train {len(train)} eval {len(ev)} acc {dc['n_acc']}", flush=True)


def stage_teacher_rollouts(ctx):
    tc = ctx.cfg["teacher_rollouts"]
    teacher = None
    for name, items in [("eval", ctx.items("eval")), ("train", ctx.items("train"))]:
        if name == "train" and "sft" not in ctx.cfg["arms"] and not any(
                a.get("fkl_prefix") == "teacher" for a in ctx.cfg["arms"].values()):
            continue
        have = ctx.teacher_data(name)
        todo = [it for it in items if it.id not in have]
        if not todo:
            continue
        teacher = teacher or ctx.load(ctx.cfg["teacher"])
        path = ctx.p("data", f"teacher_{name}.jsonl")
        chunk = tc["batch"] * 4
        for s in range(0, len(todo), chunk):
            part = todo[s:s + chunk]
            tp = [ctx.tok(D.teacher_prompt(it, ctx.tok), add_special_tokens=False).input_ids for it in part]
            resp = generate(teacher, tp, max_new_tokens=tc["max_new_tokens"], temperature=tc.get("temperature", 1.0),
                            eos_ids=[ctx.im_end, ctx.eot], pad_id=ctx.tok.pad_token_id, batch_size=tc["batch"])
            with open(path, "a") as f:
                for it, r in zip(part, resp):
                    finished = bool(r) and r[-1] in (ctx.im_end, ctx.eot)
                    text = ctx.tok.decode(r[:-1] if finished else r, skip_special_tokens=True)
                    ids = ctx.tok(" " + text.strip(), add_special_tokens=False).input_ids + ([ctx.eot] if finished else [])
                    f.write(json.dumps({"id": it.id, "response": ids, "finished": finished}) + "\n")
            print(f"[teacher_rollouts] {name}: {s + len(part)}/{len(todo)}", flush=True)
    del teacher
    free()


def _fit(ctx, key, model_path, which):
    """Fit (or reuse) the lens ``key`` on prompt set ``which``; returns its path."""
    out = ctx.p("lenses", f"{key}_{which}.pt")
    if os.path.exists(out):
        return out
    lc = ctx.cfg["lens"]
    for src_model, path in (ctx.cfg.get("existing_lenses") or {}).items():
        if src_model == model_path and which == "A" and os.path.exists(path):
            import jlens
            lens = jlens.JacobianLens.load(path)
            pf = os.path.join(os.path.dirname(path), "prompts.json")
            same = os.path.exists(pf) and jload(pf)[: lc["n_prompts"]] == ctx.lens_prompts("A")
            if lens.n_prompts == lc["n_prompts"] and same:
                os.makedirs(os.path.dirname(out), exist_ok=True)
                os.symlink(os.path.abspath(path), out)
                print(f"[lens] reuse {path} for {key}", flush=True)
                return out
    model = ctx.load(model_path)
    t0 = time.time()
    lensfit.fit_lens_local(model, ctx.tok, ctx.lens_prompts(which), out, dim_batch=lc["dim_batch"])
    print(f"[lens] {key}_{which}: {time.time() - t0:.0f}s", flush=True)
    del model
    free()
    return out


def stage_lens_base(ctx):
    for which in ("A", "B"):
        _fit(ctx, "base", ctx.cfg["student"], which)


def stage_train(ctx, arm, seed):
    cfg = ctx.cfg
    acfg = ctx.arm_config(arm, seed)
    run_dir = ctx.p("runs", f"{arm}_s{seed}")
    if os.path.exists(os.path.join(run_dir, "DONE")):
        print(f"[train] {arm}_s{seed} done", flush=True)
        return
    # two-phase arms (follow-up) start from another run's checkpoint, e.g. SFT -> RKL;
    # KL to base is still measured against cfg["student"]
    init = cfg["arms"][arm].get("init_path")
    student = ctx.load(init.format(seed=seed) if init else cfg["student"])
    student.requires_grad_(True)
    teacher = ctx.load(cfg["teacher"]) if acfg.uses_teacher_logits else None
    ref = ctx.load(cfg["student"]) if acfg.arm == "grpo" and acfg.beta > 0 else None
    td = ctx.teacher_data("train") if not acfg.on_policy else None
    tr = Trainer(acfg, student, ctx.tok, run_dir, pool=ctx.items("train"), teacher=teacher, teacher_data=td, ref=ref,
                 bridge=ctx.bridge)
    tr.train()
    del tr, student, teacher, ref
    free()


def _eval_packs(ctx, items, teacher_eval, n):
    keep = [it for it in items if it.id in teacher_eval][:n]
    sp = [ctx.tok(D.student_prompt(it), add_special_tokens=False).input_ids for it in keep]
    tp = [ctx.tok(D.teacher_prompt(it, ctx.tok), add_special_tokens=False).input_ids for it in keep]
    return M.make_packs(sp, tp, [teacher_eval[it.id] for it in keep], ctx.bridge, ctx.tok.pad_token_id,
                        ctx.cfg["data"]["eval_batch"])


class EvalCache:
    """Per-base caches: base model, base lens (set A), base residuals and readouts on
    the eval texts. Teacher residuals and readouts are shared."""

    def __init__(self, ctx):
        import jlens
        self.ctx = ctx
        cfg = ctx.cfg
        ec = cfg["eval"]
        self.items = ctx.items("eval")
        self.acc_items = ctx.items("acc")
        self.teval = ctx.teacher_data("eval")
        self.ps, self.pt = _eval_packs(ctx, self.items, self.teval, cfg["data"]["n_eval_texts"])
        self.teacher = ctx.load(cfg["teacher"])
        self.n_teacher = self.teacher.config.num_hidden_layers
        self.h_teacher = M.response_residuals(self.teacher, self.pt, ctx.device, ec["max_positions"])
        self.lens_teacher = jlens.JacobianLens.load(cfg["teacher_lens"])
        self.W_teacher = G.w_eff_of(self.teacher)
        self.teacher_topk = M.teacher_topk_all(self.h_teacher, self.lens_teacher, self.W_teacher)
        self.bases = {}

    def base(self, base_path, lens_key):
        if base_path not in self.bases:
            import jlens
            for k in list(self.bases):  # keep one base model resident
                del self.bases[k]
            free()
            b = self.ctx.load(base_path)
            lens_path = _fit(self.ctx, lens_key, base_path, "A")
            lens = jlens.JacobianLens.load(lens_path)
            h = M.response_residuals(b, self.ps, self.ctx.device, self.ctx.cfg["eval"]["max_positions"])
            self.bases[base_path] = {"model": b, "lens": lens, "W": G.w_eff_of(b), "h": h, "topk": {}}
        return self.bases[base_path]


def eval_subject(ctx, cache: EvalCache, model, base_path, base_lens_key, seed=0):
    ec = ctx.cfg["eval"]
    B = cache.base(base_path, base_lens_key)
    res = {"output": M.output_metrics(model, B["model"], cache.teacher, ctx.tok, cache.items, cache.teval,
                                      bridge=ctx.bridge, max_new_tokens=ec["max_new_tokens"],
                                      batch=ctx.cfg["data"]["eval_batch"], gen_batch=ctx.cfg["data"]["gen_batch"],
                                      device=ctx.device, seed=seed),
           "gsm8k": M.gsm8k_accuracy(model, ctx.tok, cache.acc_items, max_new_tokens=ec["max_new_tokens"],
                                     batch=ctx.cfg["data"]["gen_batch"])}
    word_ids = _token_sets(ctx)["cka"]
    res["weights"] = M.weight_deltas(model, B["model"], word_ids)
    h = M.response_residuals(model, cache.ps, ctx.device, ec["max_positions"])
    res["act"] = M.per_layer_activation_measures(h, B["h"], lens_base=B["lens"], W_base=B["W"], h_teacher=cache.h_teacher,
                                                 teacher_topk=cache.teacher_topk, n_teacher_layers=cache.n_teacher,
                                                 base_topk_cache=B["topk"])
    return res


_TOKSETS = {}


def _token_sets(ctx):
    """Phase 2 token set (``compare_models.token_set``, 2000 tokens) for CKA, and a
    disjoint random word-token set (``geometry_bootstrap.random_token_set``) for
    the Procrustes fit and test."""
    if "cka" not in _TOKSETS:
        cm, gb = G.repo_scripts()
        ac = ctx.cfg["analysis"]
        S = cm.token_set(ctx.tok, ac["n_tokens"])
        P = gb.random_token_set(ctx.tok, ac["n_proc_fit"] + ac["n_proc_test"], seed=1, exclude=set(S))
        _TOKSETS.update(cka=S, proc=P)
    return _TOKSETS


def stage_eval(ctx):
    cache = EvalCache(ctx)
    student = ctx.cfg["student"]
    todo = [("base", student, student, "base", 0)]
    for run in ctx.runs():
        for step in ctx.ckpts(run):
            todo.append((f"{run}@{step}", ctx.ckpt_path(run, step), student, "base", step))
    for s in subjects(ctx):
        todo.append((s["name"], s["donor"], s["base"], s["base_lens"], 0))
    for name, path, base_path, lens_key, step in todo:
        out = ctx.p("evals", f"{name}.json")
        if os.path.exists(out):
            continue
        t0 = time.time()
        model = cache.base(base_path, lens_key)["model"] if path == base_path else ctx.load(path)
        res = eval_subject(ctx, cache, model, base_path, lens_key)
        res.update(name=name, path=path, base=base_path, step=step, seconds=time.time() - t0)
        jdump(res, out)
        o = res["output"]["on_policy"]
        print(f"[eval] {name}: kl_to_base {o['kl_to_base']:.4f} rkl_T {o['rkl_teacher']:.3f} "
              f"gsm8k {res['gsm8k']['acc']:.3f} ({res['seconds']:.0f}s)", flush=True)
        if path != base_path:
            del model
        free()


def stage_select(ctx):
    """Pick, for each run, the checkpoint whose on-policy KL(student || base) is
    closest (in log space) to each target level. ``low`` is the largest KL that
    *every* run reaches (GRPO usually sets it). ``high`` is the largest that every
    distillation run reaches (GRPO excluded)."""
    kls = {}
    for run in ctx.runs():
        kls[run] = {}
        for step in ctx.ckpts(run):
            if step == 0:
                continue
            e = jload(ctx.p("evals", f"{run}@{step}.json"))
            kls[run][step] = max(e["output"]["on_policy"]["kl_to_base"], 1e-8)
    distill = [r for r in kls if not r.startswith("grpo")]
    levels = {"low": min(max(v.values()) for v in kls.values())}
    if distill:
        levels["high"] = min(max(kls[r].values()) for r in distill)
    sel = {"kappa": levels, "kl": kls, "selected": {}}
    for lev, kappa in levels.items():
        sel["selected"][lev] = {}
        for run, v in kls.items():
            if lev == "high" and run not in distill:
                continue
            step = min(v, key=lambda s: abs(math.log(v[s]) - math.log(kappa)))
            sel["selected"][lev][run] = {"step": step, "kl": v[step], "log_ratio": math.log(v[step] / kappa)}
    jdump(sel, ctx.p("selection.json"))
    print(json.dumps(sel["kappa"]), flush=True)


def _selected(ctx):
    sel = jload(ctx.p("selection.json"))
    levels = ctx.cfg["lens"].get("levels", ["low", "high"])
    pairs = []
    for lev in levels:
        for run, v in sel["selected"].get(lev, {}).items():
            pairs.append((lev, run, v["step"]))
    return pairs


def stage_lens(ctx):
    for lev, run, step in _selected(ctx):
        _fit(ctx, f"{run}@{step}", ctx.ckpt_path(run, step), "A")
    ns = ctx.cfg["lens"].get("noise_subject")
    if ns:
        for lev, run, step in _selected(ctx):
            if run == ns and lev == "low":
                _fit(ctx, f"{run}@{step}", ctx.ckpt_path(run, step), "B")
    for s in subjects(ctx):
        _fit(ctx, s["base_lens"], s["base"], "A")
        _fit(ctx, s["name"], s["donor"], "A")


def analyze_subject(ctx, name, path, base_path, lens_key, base_lens_key, cache, toks):
    import jlens
    ac = ctx.cfg["analysis"]
    B = cache.base(base_path, base_lens_key)
    model = ctx.load(path)
    lens_sub = jlens.JacobianLens.load(ctx.p("lenses", f"{lens_key}_A.pt"))
    W_sub = G.w_eff_of(model)
    S, P = torch.tensor(toks["cka"]), torch.tensor(toks["proc"])
    dev = ctx.device
    n_layers = model.config.num_hidden_layers
    nf = ac["n_proc_fit"]
    res = {"lens": M.lens_geometry(
        WS_sub=W_sub[S.to(W_sub.device)], lens_sub=lens_sub, WS_base=B["W"][S.to(W_sub.device)], lens_base=B["lens"],
        WS_teacher=cache.W_teacher[S.to(cache.W_teacher.device)], lens_teacher=cache.lens_teacher, n_layers=n_layers,
        n_teacher_layers=cache.n_teacher, B=ac["B"], device=dev,
        proc_W={"sub": W_sub[P.to(W_sub.device)], "base": B["W"][P.to(W_sub.device)],
                "teacher": cache.W_teacher[P.to(cache.W_teacher.device)]},
        proc_fit=torch.arange(nf, device=dev), proc_test=torch.arange(nf, len(P), device=dev))}
    h = M.response_residuals(model, cache.ps, dev, ctx.cfg["eval"]["max_positions"])
    res["act_own"] = M.per_layer_activation_measures(
        h, B["h"], lens_base=B["lens"], W_base=B["W"], lens_sub=lens_sub, W_sub=W_sub, h_teacher=cache.h_teacher,
        teacher_topk=cache.teacher_topk, n_teacher_layers=cache.n_teacher, base_topk_cache=B["topk"])
    del h
    # grafting on the eval texts, with the teacher's distribution for teacher-gain recovery
    ng = ac["graft_texts"]
    packs = []
    n = 0
    for p in cache.ps:
        packs.append(p)
        n += p.input_ids.shape[0]
        if n >= ng:
            break
    with torch.no_grad():
        tl = [ctx.bridge.teacher_logits_to_student(M.response_logits(cache.teacher, q.to(dev))).float()
              for q in cache.pt[: len(packs)]]  # fp32 for the same reason as graft_profile's donor cache
    grafter = GR.Grafter(B["model"], model)
    prof = GR.graft_profile(grafter, packs, GR.standard_specs(n_layers), teacher_logits=tl, device=dev)
    res["graft"] = {"specs": prof,
                    "revert": [prof[f"revert_{i}"]["recovery"] for i in range(n_layers)],
                    "only": [prof[f"only_{i}"]["recovery"] for i in range(n_layers)],
                    "suffix": [prof[f"suffix_{k}"]["recovery"] for k in range(1, n_layers + 1)],
                    "suffixblocks": [prof[f"suffixblocks_{k}"]["recovery"] for k in range(1, n_layers + 1)],
                    "prefix": [prof[f"prefix_{k}"]["recovery"] for k in range(1, n_layers + 1)],
                    "teacher_suffix": [prof[f"suffix_{k}"].get("teacher_recovery") for k in range(1, n_layers + 1)]}
    del grafter, tl, model
    free()
    return res


def stage_analyze(ctx):
    import jlens
    cache = EvalCache(ctx)
    toks = _token_sets(ctx)
    student = ctx.cfg["student"]
    todo = []
    for lev, run, step in _selected(ctx):
        todo.append((f"{run}@{step}", ctx.ckpt_path(run, step), student, f"{run}@{step}", "base"))
    for s in subjects(ctx):
        todo.append((s["name"], s["donor"], s["base"], s["name"], s["base_lens"]))
    seen = set()
    for name, path, base_path, lens_key, base_lens_key in todo:
        out = ctx.p("analysis", f"{name}.json")
        if name in seen or os.path.exists(out):
            continue
        seen.add(name)
        t0 = time.time()
        res = analyze_subject(ctx, name, path, base_path, lens_key, base_lens_key, cache, toks)
        res.update(name=name, seconds=time.time() - t0)
        jdump(res, out)
        print(f"[analyze] {name} ({res['seconds']:.0f}s)", flush=True)
    # lens-noise floors: base A vs B, and the noise subject A vs B (paired)
    out = ctx.p("analysis", "lens_noise.json")
    if not os.path.exists(out):
        noise = {}
        Bm = cache.base(student, "base")
        S = torch.tensor(toks["cka"]).to(Bm["W"].device)
        la, lb = (jlens.JacobianLens.load(ctx.p("lenses", f"base_{w}.pt")) for w in "AB")
        WS = Bm["W"][S]
        noise["base_A_vs_B"] = [G.cka_grams(G.unit_gram(WS, la.jacobians[l]), G.unit_gram(WS, lb.jacobians[l]))
                                for l in la.source_layers]
        ns = ctx.cfg["lens"].get("noise_subject")
        for lev, run, step in _selected(ctx):
            pB = ctx.p("lenses", f"{run}@{step}_B.pt")
            if run == ns and lev == "low" and os.path.exists(pB):
                m = ctx.load(ctx.ckpt_path(run, step))
                Ws = G.w_eff_of(m)[S]
                sa, sb = jlens.JacobianLens.load(ctx.p("lenses", f"{run}@{step}_A.pt")), jlens.JacobianLens.load(pB)
                noise["subject"] = f"{run}@{step}"
                noise["paired_A"] = [G.cka_grams(G.unit_gram(Ws, sa.jacobians[l]), G.unit_gram(WS, la.jacobians[l]))
                                     for l in la.source_layers]
                noise["paired_B"] = [G.cka_grams(G.unit_gram(Ws, sb.jacobians[l]), G.unit_gram(WS, lb.jacobians[l]))
                                     for l in la.source_layers]
                del m
        jdump(noise, out)


def _profiles(ctx, name):
    e = jload(ctx.p("evals", f"{name}.json"))
    prof = {"weights": e["weights"], "act": e["act"]}
    a = ctx.p("analysis", f"{name}.json")
    if os.path.exists(a):
        a = jload(a)
        prof["lens"], prof["graft"] = a["lens"], a["graft"]
    return prof


def stage_fingerprint(ctx):
    fc = ctx.cfg["fingerprint"]
    sel = jload(ctx.p("selection.json"))
    out = {}
    queries = {s["name"]: _profiles(ctx, s["name"]) for s in subjects(ctx)}
    for lev, runs in sel["selected"].items():
        refs = []
        for run, v in runs.items():
            arm, seed = run.rsplit("_s", 1)
            refs.append({"label": arm, "seed": int(seed), "profiles": _profiles(ctx, f"{run}@{v['step']}")})
        if len({r["label"] for r in refs}) < 2:
            continue
        full = FP.run_fingerprint(refs, queries, n_bins=fc["n_bins"], n_perm=fc["n_perm"])
        # the fixed-frame-only variant needs no refitted lens and no grafting
        ff = {k: v for k, v in FP.DEFAULT_FEATURES.items() if k in ("w_attn", "w_mlp", "res_change", "ff_readout_change")}
        fixed = FP.run_fingerprint(refs, queries, n_bins=fc["n_bins"], n_perm=fc["n_perm"], features=ff)
        out[lev] = {"all_features": full, "fixed_frame_only": fixed}
        r = full["queries"]
        loo = full["loo"] or {"accuracy": float("nan"), "chance": float("nan")}
        print(f"[fingerprint] {lev}: loo acc {loo['accuracy']:.2f} (chance {loo['chance']:.2f}), "
              f"sep {full['separability']['ratio']:.2f}; "
              + "; ".join(f"{q}: {v['assign']['assigned']} (nearest {v['assign']['nearest']})" for q, v in r.items()),
              flush=True)
    jdump(out, ctx.p("fingerprint.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", required=True, choices=STAGES + ["all"])
    ap.add_argument("--arm")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    ctx = Ctx(cfg)
    stages = STAGES if a.stage == "all" else [a.stage]
    for st in stages:
        t0 = time.time()
        if st == "train":
            pairs = [(a.arm, a.seed)] if a.stage == "train" else [(arm, s) for arm in cfg["arms"] for s in cfg["seeds"]]
            for arm, seed in pairs:
                stage_train(ctx, arm, seed)
            if a.stage == "train":
                continue  # per-run DONE files are written by the trainer
        else:
            globals()[f"stage_{st}"](ctx)
        ctx.done(st)
        print(f"[stage {st}] {time.time() - t0:.0f}s", flush=True)
    if a.stage == "all":
        ctx.done("ALL")


if __name__ == "__main__":
    main()
