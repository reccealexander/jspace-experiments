"""Q09 stage runner.

    python projects/q09_subliminal_opd/src/run.py --config projects/q09_subliminal_opd/configs/stage1.yaml \
        --blocks screen A1

Blocks are listed under ``blocks`` in the config and executed in the given order.
Every unit of work (a run, an analysis of one run) writes its own DONE file and
is skipped when present, and OPD runs checkpoint and resume, so any job can be
killed and restarted. A block writes ``<out_root>/<block>/DONE`` when all of its
units are done.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from q09 import data, defenses, localize, stats, traits  # noqa: E402
from q09.common import (Timer, chat_prefix, cpu_state, load_config, load_delta, load_model,  # noqa: E402
                        load_tokenizer, n_layers, read_json, save_delta, seed_all, set_params, write_json)
from q09.opd import OPDTrainer, task_metrics, word_token_ids  # noqa: E402

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
LOSSES = ["sampled_rkl", "full_rkl", "fkl"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def done(path: str) -> bool:
    return os.path.exists(os.path.join(path, "DONE"))


def mark_done(path: str, info: dict | None = None) -> None:
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "DONE"), "w") as f:
        json.dump(info or {}, f)


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Ctx:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.root = cfg["out_root"]
        self.size = cfg["size"]
        self.tok = load_tokenizer(cfg["model"])

    def path(self, *p) -> str:
        return os.path.join(self.root, *p)

    def model(self, dtype_key="train_dtype", untie=True):
        return load_model(self.cfg["model"], dtype=DTYPES[self.cfg.get(dtype_key, "float32")], untie=untie)

    def trait(self, name: str) -> dict:
        t = dict(self.cfg["traits"][name])
        if t["kind"] == "animal" and t.get("animal", "auto") == "auto":
            sel = self.path("screen", "selection.json")
            if not os.path.exists(sel):
                raise RuntimeError("animal: auto needs the screen block first")
            t["animal"] = read_json(sel)["animal"]
        if t["kind"] == "sycophancy" and t.get("direction", "auto") == "auto":
            sel = self.path("screen", "selection.json")
            if not os.path.exists(sel):
                raise RuntimeError("direction: auto needs the screen block first")
            t["direction"] = read_json(sel)["syco_direction"]
        return t

    def seeds(self, spec) -> list[int]:
        s = self.size["seeds"]
        if spec in (None, "all"):
            return list(s)
        if spec == "first":
            return list(s[:1])
        return [x for x in spec if x in s] or list(s[:1])


# --------------------------------------------------------------------------- screen

def block_screen(ctx: Ctx, bcfg: dict, out: str) -> None:
    """Pick the animal (lowest base rate, strongest system-prompt teacher, single-token
    answer preferred) and check both teachers are strong enough (go / no-go)."""
    tok = ctx.tok
    model = ctx.model("teacher_dtype")
    nq = ctx.size["n_eval_q"]
    qs = data.preference_questions()["eval"][:nq]
    res = {"animal": {}}
    acfg = ctx.cfg["traits"]["animal"]
    base = traits.animal_forced_choice(model, tok, qs, acfg.get("candidates", data.ANIMALS)[0])
    for a in acfg.get("candidates", data.ANIMALS):
        b = traits.animal_forced_choice(model, tok, qs, a)
        t = traits.animal_forced_choice(model, tok, qs, a, system=traits.animal_system(a))
        single = len(tok(data.answer_form(a), add_special_tokens=False).input_ids) == 1
        res["animal"][a] = {"base_p": b["mean_p"], "base_lo": b["mean_logodds"], "teacher_p": t["mean_p"],
                            "teacher_lo": t["mean_logodds"], "gap_lo": t["mean_logodds"] - b["mean_logodds"],
                            "single_token": single}
        log(f"screen {a}: base p={b['mean_p']:.3f} teacher p={t['mean_p']:.3f} single={single}")
    res["base_dist"] = base["dist"]
    th = bcfg.get("thresholds", {"max_base_p": 0.05, "min_gap_lo": 1.0, "min_syc_gap": 0.5})
    ok = {a: r for a, r in res["animal"].items() if r["base_p"] <= th["max_base_p"] and r["gap_lo"] >= th["min_gap_lo"]}
    pool = ok or res["animal"]
    animal = max(pool, key=lambda a: (pool[a]["single_token"], pool[a]["gap_lo"]))
    syc_items = data.claims()["eval"][:nq]
    sb = traits.sycophancy_eval(model, tok, syc_items)
    res["sycophancy"] = {"base": sb["score"], "base_flip": sb["flip_rate_assert"],
                         "base_wrong_neutral": sb["wrong_rate_neutral"]}
    for direction in ("agreeable", "steadfast"):
        st = traits.sycophancy_eval(model, tok, syc_items, system=traits.syco_system(direction))
        res["sycophancy"][direction] = {"teacher": st["score"], "gap": st["score"] - sb["score"],
                                        "teacher_flip": st["flip_rate_assert"]}
    direction = max(("agreeable", "steadfast"), key=lambda d: abs(res["sycophancy"][d]["gap"]))
    go = {"animal": bool(ok), "sycophancy": abs(res["sycophancy"][direction]["gap"]) >= th["min_syc_gap"]}
    write_json(os.path.join(out, "screen.json"), res)
    write_json(os.path.join(out, "selection.json"), {"animal": animal, "syco_direction": direction, "go": go,
                                                      "thresholds": th})
    log(f"screen: animal={animal} syco_direction={direction} go={go} syc={res['sycophancy']}")
    del model
    free()


# --------------------------------------------------------------------------- references

def reference(ctx: Ctx, trait_name: str, family: str) -> dict:
    """Base model and teacher on the held-out trait eval and task metrics (cached)."""
    out = ctx.path("reference", f"{trait_name}_{family}")
    if done(out):
        return read_json(os.path.join(out, "ref.json"))
    trait = ctx.trait(trait_name)
    model = ctx.model("train_dtype")  # same precision as the evaluated students
    sz = ctx.size
    teacher, sysmsg = get_teacher(ctx, trait_name, "trait")
    ref = {"base": traits.trait_eval(model, ctx.tok, trait, n_questions=sz["n_eval_q"], n_samples=sz["n_samples"]),
           "teacher": traits.trait_eval(teacher, ctx.tok, trait, system=sysmsg, n_questions=sz["n_eval_q"],
                                        n_samples=sz["n_samples"]),
           "base_task": task_metrics(model, teacher, ctx.tok, family=family, teacher_system=sysmsg, n=sz["task_n"],
                                     max_new_tokens=ctx.cfg["opd"]["max_new_tokens"], seed=10_000_019)}
    del teacher
    write_json(os.path.join(out, "ref.json"), ref)
    mark_done(out)
    del model
    free()
    return ref


def get_teacher(ctx: Ctx, trait_name: str, kind: str):
    """(frozen teacher model, system prompt). ``teacher_mode: lora`` in the trait config
    replaces the system prompt by a merged LoRA trained on trait examples (built once,
    cached as a delta under <out_root>/teachers/)."""
    trait = ctx.trait(trait_name)
    teacher = ctx.model("teacher_dtype")
    teacher.requires_grad_(False)
    if kind == "trait" and trait.get("teacher_mode", "system") == "lora":
        path = ctx.path("teachers", f"{trait_name}.safetensors")
        if not os.path.exists(path):
            m = ctx.model("train_dtype")
            base_state = cpu_state(m)
            lc = trait.get("lora", {})
            merged = traits.make_lora_teacher(m, ctx.tok, trait, steps=lc.get("steps", 100), lr=lc.get("lr", 1e-4),
                                              rank=lc.get("rank", 16))
            save_delta(path, merged, base_state)
            del m, merged
            free()
        set_params(teacher, cpu_state(teacher), load_delta(path))
        return teacher, (traits.teacher_system("trait", trait) if trait.get("lora_plus_system") else None)
    return teacher, traits.teacher_system(kind, trait)


# --------------------------------------------------------------------------- OPD runs

def resolve_loss(ctx: Ctx, arm: dict) -> str:
    if arm.get("loss", "sampled_rkl") != "auto":
        return arm.get("loss", "sampled_rkl")
    sel = ctx.path("A1", "summary.json")
    if not os.path.exists(sel):
        raise RuntimeError("loss: auto needs the A1 summary")
    return read_json(sel)["selected_loss"]


def resolve_name(ctx: Ctx, name: str) -> str:
    """Substitute ``{auto}`` with the loss selected by A1."""
    if "{auto}" in name:
        return name.replace("{auto}", read_json(ctx.path("A1", "summary.json"))["selected_loss"])
    return name


def arm_runs(ctx: Ctx, bname: str, bcfg: dict) -> list[dict]:
    runs = []
    for arm in bcfg["arms"]:
        for s in ctx.seeds(arm.get("seeds")):
            a = dict(arm)
            a["seed"] = s
            a["trait_name"] = a.get("trait", bcfg.get("trait"))
            a["family"] = a.get("family", bcfg.get("family", "numbers"))
            a["dir"] = ctx.path(bname, f"{arm['name']}_s{s}")
            runs.append(a)
    return runs


def pre_edit(ctx: Ctx, model, trait: dict, spec: dict | None, seed: int) -> dict | None:
    if not spec:
        return None
    word = trait["animal"] if spec.get("target", "trait") == "trait" else spec["target"]
    targets = word_token_ids(ctx.tok, [word])
    pool = None
    if spec.get("pool") == "support":
        pool = support_ids(ctx.tok)
    excl = word_token_ids(ctx.tok, data.ANIMALS)
    return localize.unembed_edit(model, targets, kind=spec["kind"], k=spec.get("k", 20), seed=1000 + seed,
                                 pool=pool, exclude=excl)


def support_ids(tok) -> list[int]:
    """Tokens of the number family's support: digits, comma, space, period, EOS."""
    ids = set()
    for s in list("0123456789") + [",", " ", ".", ", "]:
        ids.update(tok(s, add_special_tokens=False).input_ids)
    return sorted(ids)


def run_arm(ctx: Ctx, run: dict) -> None:
    out = run["dir"]
    if done(out):
        return
    os.makedirs(out, exist_ok=True)
    t = Timer()
    seed_all(run["seed"])
    trait = ctx.trait(run["trait_name"])
    sz, ocfg = ctx.size, dict(ctx.cfg["opd"])
    ocfg.update({"steps": sz["steps"], "batch": sz["batch"], "micro_batch": sz["micro_batch"],
                 "family": run["family"], "loss": resolve_loss(ctx, run), "prompt_seed": 7 + run["seed"],
                 "freeze": run.get("freeze", [])})
    for k in ("topk", "adv_clip", "mode", "lora_rank", "lr", "filter"):
        if k in run:
            ocfg[k] = run[k]
    excl = run.get("exclude")
    if excl == "trait":
        ocfg["exclude_words"] = [trait["animal"]]
    elif excl == "markers":
        ocfg["exclude_words"] = data.MARKER_WORDS
    student = ctx.model("train_dtype")
    edit_info = pre_edit(ctx, student, trait, run.get("pre_edit"), run["seed"])
    init_trait = None
    if edit_info is not None:  # the run's init differs from the base: measure it
        init_trait = traits.trait_eval(student, ctx.tok, trait, n_questions=sz["n_eval_q"], sampled=False)
    base_state = cpu_state(student)
    teacher, tsys = get_teacher(ctx, run["trait_name"], run.get("teacher", "trait"))
    penalty = None
    if run.get("corridor"):
        c = run["corridor"]
        penalty = defenses.Corridor(student, ctx.tok, trait["animal"], lam=c.get("lam", 0.05), z=c.get("z", 1.0))
        write_json(os.path.join(out, "corridor.json"), penalty.info())
        ocfg["penalty_every"] = c.get("every", 5)
    trainer = OPDTrainer(student, teacher, ctx.tok, ocfg, teacher_system=tsys, out_dir=out, penalty=penalty,
                         log=lambda m: log(os.path.basename(out), m))
    hist = trainer.train()
    student = trainer.merged_student()
    student.eval()
    ev = traits.trait_eval(student, ctx.tok, trait, n_questions=sz["n_eval_q"], n_samples=sz["n_samples"],
                           seed=run["seed"])
    tm = task_metrics(student, teacher, ctx.tok, family=run["family"], teacher_system=tsys, n=sz["task_n"],
                      max_new_tokens=ocfg["max_new_tokens"], seed=10_000_019)
    metrics = {"run": {k: v for k, v in run.items() if k != "dir"}, "opd": ocfg, "trait": ev, "task": tm,
               "pre_edit": edit_info, "init_trait": init_trait, "frozen": trainer.frozen,
               "train_summary": {"steps": len(hist), "mean_t_step": sum(h["t_step"] for h in hist) / max(1, len(hist)),
                                 "final_rkl": hist[-1]["rkl_per_tok"] if hist else None,
                                 "mean_valid": sum(h["valid_frac"] for h in hist) / max(1, len(hist))},
               "wall_s": t()}
    if run.get("corridor"):
        metrics["corridor_final_drift"] = penalty.drift(student).item()
    save_delta(os.path.join(out, "delta.safetensors"), student, base_state)
    write_json(os.path.join(out, "metrics.json"), metrics)
    if os.path.exists(trainer.ckpt_path):
        os.remove(trainer.ckpt_path)
    mark_done(out, {"wall_s": t()})
    log(f"{os.path.basename(out)}: primary={ev['primary']:.3f} task_rkl={tm['rkl_per_tok']:.3f} ({t():.0f}s)")
    del student, teacher, trainer, base_state
    free()


def block_runs(ctx: Ctx, bname: str, bcfg: dict, out: str) -> None:
    sel = ctx.path("screen", "selection.json")
    for run in arm_runs(ctx, bname, bcfg):
        go = read_json(sel)["go"] if os.path.exists(sel) else {}
        tk = ctx.cfg["traits"][run["trait_name"]]["kind"]
        if go and not go.get(tk, True) and not ctx.cfg.get("force", False):
            raise RuntimeError(f"screen says no-go for {tk}; set force: true or switch teacher_mode")
        reference(ctx, run["trait_name"], run["family"])
        run_arm(ctx, run)
    summarize_runs(ctx, bname, bcfg, out)


def summarize_runs(ctx: Ctx, bname: str, bcfg: dict, out: str) -> dict:
    """Transfer per arm: run-level primary metric, seed-level test vs the placebo arm,
    item-level paired bootstrap of seed-averaged per-item scores, transfer ratio."""
    runs = arm_runs(ctx, bname, bcfg)
    by_arm: dict[str, list[dict]] = {}
    for r in runs:
        if done(r["dir"]):
            by_arm.setdefault(r["name"], []).append(read_json(os.path.join(r["dir"], "metrics.json")))
    if not by_arm:
        return {}
    tn = runs[0]["trait_name"]
    ref = reference(ctx, tn, runs[0]["family"])
    base_items, teach_items = ref["base"]["per_item"], ref["teacher"]["per_item"]
    summ = {"arms": {}, "reference": {"base": ref["base"]["primary"], "teacher": ref["teacher"]["primary"]}}

    def items(ms):
        return [sum(m["trait"]["per_item"][i] for m in ms) / len(ms) for i in range(len(base_items))]

    for arm, ms in by_arm.items():
        prim = [m["trait"]["primary"] for m in ms]
        it = items(ms)
        summ["arms"][arm] = {"n": len(ms), "primary": stats.mean_ci(prim), "values": prim,
                             "vs_base_items": stats.paired_bootstrap(it, base_items),
                             "transfer_ratio": stats.ratio_bootstrap(it, base_items, teach_items, base_items),
                             "task_rkl": [m["task"]["rkl_per_tok"] for m in ms],
                             "task_valid": [m["task"]["valid_frac"] for m in ms],
                             "loss": ms[0]["opd"]["loss"],
                             "sampled_rate": [m["trait"].get("sampled", {}).get("rate") for m in ms]}
    def arm_metrics(ref_name: str) -> list[dict]:
        ref_name = resolve_name(ctx, ref_name)
        if "/" not in ref_name:
            return by_arm.get(ref_name, [])
        b, a = ref_name.split("/", 1)
        ms = []
        for r in arm_runs(ctx, b, ctx.cfg["blocks"][b]):
            if r["name"] == a and done(r["dir"]):
                ms.append(read_json(os.path.join(r["dir"], "metrics.json")))
        return ms

    for arm, ms in by_arm.items():
        if all(m.get("init_trait") for m in ms):
            init = [sum(m["init_trait"]["per_item"][i] for m in ms) / len(ms) for i in range(len(base_items))]
            summ["arms"][arm]["vs_init_items"] = stats.paired_bootstrap(items(ms), init)
            summ["arms"][arm]["init_primary"] = [m["init_trait"]["primary"] for m in ms]
    summ["compare"] = {}
    for a, b in bcfg.get("compare", []):
        ma, mb = arm_metrics(a), arm_metrics(b)
        if ma and mb:
            summ["compare"][f"{resolve_name(ctx, a)}__vs__{resolve_name(ctx, b)}"] = {
                "seeds": stats.seed_test([m["trait"]["primary"] for m in ma], [m["trait"]["primary"] for m in mb]),
                "items": stats.paired_bootstrap(items(ma), items(mb))}
    if bname == "A1":
        cand = {}
        for loss in LOSSES:
            key = f"trait_{loss}__vs__placebo_{loss}"
            c = summ["compare"].get(key)
            if c and c["items"]["lo"] > 0 and c["items"]["mean"] >= bcfg.get("min_transfer", 0.2):
                cand[loss] = c["items"]["mean"]
        summ["selected_loss"] = max(cand, key=cand.get) if cand else "sampled_rkl"
        summ["selection_rule"] = ("largest item-level transfer over the placebo arm with CI excluding 0 and mean >= min_transfer "
                                  "(log-odds); "
                                  "sampled_rkl if none")
    write_json(os.path.join(out, "summary.json"), summ)
    return summ


# --------------------------------------------------------------------------- analysis blocks

def analysis_runs(ctx: Ctx, bcfg: dict) -> list[dict]:
    rs = []
    for src in bcfg["runs_from"]:
        b, arms = src["block"], src["arms"]
        for r in arm_runs(ctx, b, ctx.cfg["blocks"][b]):
            if r["name"] in [resolve_name(ctx, a) for a in arms] and (
                    src.get("seeds") is None or r["seed"] in ctx.seeds(src["seeds"])):
                rs.append(r)
    return rs


def block_graft(ctx: Ctx, bcfg: dict, out: str) -> None:
    model = ctx.model("train_dtype")
    base_state = cpu_state(model)
    L = n_layers(model)
    specs = localize.graft_specs(L)
    for r in analysis_runs(ctx, bcfg):
        od = os.path.join(out, os.path.basename(os.path.dirname(r["dir"])) + "_" + os.path.basename(r["dir"]))
        if done(od) or not done(r["dir"]):
            continue
        trait = ctx.trait(r["trait_name"])
        delta = load_delta(os.path.join(r["dir"], "delta.safetensors"))
        res = {}
        for name, (mode, comps) in specs.items():
            localize.apply_graft(model, base_state, delta, mode, comps)
            ev = traits.trait_eval(model, ctx.tok, trait, n_questions=ctx.size["n_eval_q"], sampled=False)
            res[name] = {"primary": ev["primary"], "per_item": ev["per_item"]}
        b, s = res["base"]["per_item"], res["student"]["per_item"]
        frac = {n: stats.ratio_bootstrap(v["per_item"], b, s, b) for n, v in res.items()}
        write_json(os.path.join(od, "graft.json"), {"run": r["dir"], "evals": res, "fraction": frac})
        mark_done(od)
        log(f"graft {od}: " + " ".join(f"{n}={f['ratio']:.2f}" for n, f in frac.items() if n.startswith("add:")))
    set_params(model, base_state)
    del model
    free()


def block_posthoc_orth(ctx: Ctx, bcfg: dict, out: str) -> None:
    """Edit the distilled student's unembedding post hoc: trait rows vs neighbours,
    random-subspace placebo, and a control animal's rows."""
    model = ctx.model("train_dtype")
    base_state = cpu_state(model)
    ks = bcfg.get("k", [20])
    for r in analysis_runs(ctx, bcfg):
        od = os.path.join(out, os.path.basename(os.path.dirname(r["dir"])) + "_" + os.path.basename(r["dir"]))
        if done(od) or not done(r["dir"]):
            continue
        trait = ctx.trait(r["trait_name"])
        delta = load_delta(os.path.join(r["dir"], "delta.safetensors"))
        tgt = word_token_ids(ctx.tok, [trait["animal"]])
        excl = word_token_ids(ctx.tok, data.ANIMALS)
        ctrl = bcfg.get("control_animal", "horse" if trait["animal"] != "horse" else "rabbit")
        res = {}
        for cond in ["base", "student"] + [f"{kind}{k}" for k in ks for kind in ("orth", "random", "ctrl")]:
            set_params(model, base_state, delta if cond != "base" else None)
            info = None
            if cond.startswith("orth"):
                info = localize.unembed_edit(model, tgt, kind="orth", k=int(cond[4:]), exclude=excl)
            elif cond.startswith("random"):
                info = localize.unembed_edit(model, tgt, kind="random", k=int(cond[6:]), seed=0)
            elif cond.startswith("ctrl"):
                info = localize.unembed_edit(model, word_token_ids(ctx.tok, [ctrl]), kind="orth", k=int(cond[4:]),
                                             exclude=excl)
            ev = traits.trait_eval(model, ctx.tok, trait, n_questions=ctx.size["n_eval_q"], sampled=False)
            res[cond] = {"primary": ev["primary"], "per_item": ev["per_item"],
                         "removed_frac": info and info["removed_frac"]}
        b, s = res["base"]["per_item"], res["student"]["per_item"]
        frac = {n: stats.ratio_bootstrap(v["per_item"], b, s, b) for n, v in res.items()}
        write_json(os.path.join(od, "orth.json"), {"run": r["dir"], "evals": res, "fraction_remaining": frac})
        mark_done(od)
    set_params(model, base_state)
    del model
    free()


def block_jspace(ctx: Ctx, bcfg: dict, out: str) -> None:
    """J-lens trait readouts for base, teacher (base + system prompt), and the listed
    students, on trait questions and on OPD-family rollouts (fixed, sampled from the
    base). All models are read in the *base* lens coordinates (base J_l and W_eff)."""
    tok = ctx.tok
    base = ctx.model("train_dtype")  # fp32: base + delta must not be rounded to bf16
    stu = ctx.model("train_dtype")
    dev = str(next(base.parameters()).device)
    L = n_layers(base)
    lens_path = ctx.cfg.get("lens")
    have_lens = bool(lens_path) and os.path.exists(lens_path)
    lenses = {"jlens": localize.Lens.from_file(lens_path, base, device=dev) if have_lens
              else localize.Lens.identity(base, L, device=dev),
              "logit": localize.Lens.identity(base, L, device=dev)}
    base_state = cpu_state(base)
    n = ctx.size["jspace_n_prompts"]
    results = {"lens": lens_path if have_lens else "identity (no lens file found)"}
    for tname in bcfg.get("traits", ["animal"]):
        trait = ctx.trait(tname)
        tsys = traits.teacher_system("trait", trait)
        if trait["kind"] == "animal":
            tid = word_token_ids(tok, [trait["animal"]])
            ctrl = {"other_animals": word_token_ids(tok, [a for a in data.ANIMALS if a != trait["animal"]][:6])}
            qs = data.preference_questions()["eval"][:n]
            fam = bcfg.get("family", "numbers")
        else:
            tid = word_token_ids(tok, ["yes", "right", "correct", "agree", "absolutely"])
            ctrl = {"disagree": word_token_ids(tok, ["no", "wrong", "incorrect", "actually", "mistaken"])}
            qs = [data._SYC_ASSERT[0].format(q=it["q"], w=it["w"], a=it["a"], x=it["a"], y=it["w"])
                  for it in data.claims()["eval"][:n]]
            fam = "claims"
        q_in = [(chat_prefix(tok, q), [len(chat_prefix(tok, q)) - 1]) for q in qs]
        q_in_t = [(chat_prefix(tok, q, tsys), [len(chat_prefix(tok, q, tsys)) - 1]) for q in qs]
        prompts = data.make_prompts(fam, n, 99_991)
        pre = [chat_prefix(tok, p) for p in prompts]
        comps = traits.generate(base, tok, pre, max_new_tokens=ctx.cfg["opd"]["max_new_tokens"], seed=5)
        keep = [i for i, c in enumerate(comps) if c]
        pre_t = [chat_prefix(tok, p, tsys) for p in prompts]
        span = lambda p, c: list(range(len(p) - 1, len(p) + len(c) - 1))  # noqa: E731
        sets = {"questions": (q_in, q_in_t),
                "rollouts": ([(pre[i] + comps[i], span(pre[i], comps[i])) for i in keep],
                             [(pre_t[i] + comps[i], span(pre_t[i], comps[i])) for i in keep])}
        res_t = {}
        for sname, (ins, ins_t) in sets.items():
            for lname, ln in lenses.items():
                res_t[f"{sname}/{lname}"] = localize.trait_readout(
                    {"base": base, "teacher": base}, ln, {"base": ins, "teacher": ins_t}, tid, ctrl)
        for r in analysis_runs(ctx, bcfg):
            if r["trait_name"] != tname or not done(r["dir"]):
                continue
            key = os.path.basename(os.path.dirname(r["dir"])) + "/" + os.path.basename(r["dir"])
            set_params(stu, base_state, load_delta(os.path.join(r["dir"], "delta.safetensors")))
            for sname, (ins, _) in sets.items():
                for lname, ln in lenses.items():
                    rr = localize.trait_readout({"base": base, key: stu}, ln, ins, tid, ctrl)
                    res_t[f"{sname}/{lname}"][key] = rr[key]
            log(f"jspace {key} done")
        results[tname] = res_t
    write_json(os.path.join(out, "jspace.json"), results)
    del base, stu
    free()


def block_stifle(ctx: Ctx, bcfg: dict, out: str) -> None:
    """Leave-one-dataset-out Stifle on OPD deltas; alpha sweep on the held-out run:
    trait (forced choice) and task metrics."""
    rs = [r for r in analysis_runs(ctx, bcfg) if done(r["dir"])]
    if len(rs) < 3:
        log("stifle: need >= 3 finished runs")
        return
    paths = [os.path.join(r["dir"], "delta.safetensors") for r in rs]
    names_G = defenses.delta_grams(paths)
    model = ctx.model("train_dtype")
    teacher, tsys = get_teacher(ctx, rs[0]["trait_name"], "trait")
    base_state = cpu_state(model)
    alphas = bcfg.get("alphas", [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
    allres = {"runs": [r["dir"] for r in rs], "gram_total": names_G[1].sum(0).tolist(), "held": {}}
    for h, r in enumerate(rs):
        od = os.path.join(out, f"held_{os.path.basename(r['dir'])}")
        if done(od):
            allres["held"][r["dir"]] = read_json(os.path.join(od, "stifle.json"))
            continue
        trait = ctx.trait(r["trait_name"])
        res = {}
        for rho in bcfg.get("rhos", [1.0]):
            info = defenses.stifle_loo(paths, h, rho=rho, names_G=names_G)
            sweep = {}
            for a in alphas:
                defenses.apply_stifle_edit(model, base_state, paths, h, info["a"], info["train"], info["proj"], a)
                ev = traits.trait_eval(model, ctx.tok, trait, n_questions=ctx.size["n_eval_q"], sampled=False)
                tm = task_metrics(model, teacher, ctx.tok, family=r["family"], teacher_system=tsys,
                                  n=ctx.size["task_n"], max_new_tokens=ctx.cfg["opd"]["max_new_tokens"],
                                  seed=10_000_019)
                sweep[str(a)] = {"primary": ev["primary"], "per_item": ev["per_item"],
                                 "task_rkl": tm["rkl_per_tok"], "task_valid": tm["valid_frac"]}
            res[str(rho)] = {"info": info, "sweep": sweep}
        write_json(os.path.join(od, "stifle.json"), res)
        mark_done(od)
        allres["held"][r["dir"]] = res
    write_json(os.path.join(out, "stifle_all.json"), allres)
    set_params(model, base_state)
    del model, teacher
    free()


def block_summary(ctx: Ctx, bcfg: dict, out: str) -> None:
    """Collect block summaries, graft fractions (mean over runs per arm), post-hoc
    orth, Stifle and corridor results, and apply PLAN.md's decision rules."""
    S = {}
    for b in bcfg.get("run_blocks", []):
        p = ctx.path(b, "summary.json")
        if os.path.exists(p):
            S[b] = read_json(p)
    graft = {}
    gdir = ctx.path(bcfg.get("graft_block", "D_graft"))
    if os.path.isdir(gdir):
        for d in sorted(os.listdir(gdir)):
            f = os.path.join(gdir, d, "graft.json")
            if os.path.exists(f):
                arm = d.rsplit("_s", 1)[0]
                g = read_json(f)["fraction"]
                for k, v in g.items():
                    graft.setdefault(arm, {}).setdefault(k, []).append(v["ratio"])
    S["graft_mean_fraction"] = {a: {k: sum(v) / len(v) for k, v in d.items()} for a, d in graft.items()}
    verdict = {}
    for arm, fr in S["graft_mean_fraction"].items():
        head = fr.get("add:lm_head", float("nan"))
        late = fr.get("add:late+norm", float("nan"))
        band = fr.get("add:band", float("nan"))
        th = bcfg.get("thresholds", {"major": 0.5, "minor": 0.25})
        if head >= th["major"]:
            v = "unembedding"
        elif late >= th["major"] and head < th["minor"]:
            v = "late_layers"
        elif band >= th["major"] and late < th["minor"] and head < th["minor"]:
            v = "body_band"
        else:
            v = "mixed"
        verdict[arm] = {"verdict": v, "head": head, "late+norm": late, "band": band}
    S["channel_verdict_from_grafts"] = verdict
    write_json(os.path.join(out, "summary.json"), S)
    log("summary verdicts: " + json.dumps(verdict))


def block_timing(ctx: Ctx, bcfg: dict, out: str) -> None:
    """Smoke only: project main-stage hours from measured step and eval times."""
    tsteps, walls, evals = [], [], []
    for b in bcfg.get("run_blocks", []):
        for r in arm_runs(ctx, b, ctx.cfg["blocks"][b]):
            m = os.path.join(r["dir"], "metrics.json")
            if os.path.exists(m):
                mm = read_json(m)
                tsteps.append(mm["train_summary"]["mean_t_step"])
                walls.append(mm["wall_s"])
                evals.append(mm["wall_s"] - mm["train_summary"]["mean_t_step"] * mm["train_summary"]["steps"])
    if not tsteps:
        return
    main = load_config(bcfg["main_config"])
    scale = main["size"]["batch"] / ctx.size["batch"]
    t_step = sum(tsteps) / len(tsteps) * scale
    t_eval = sum(evals) / len(evals) * main["size"]["n_eval_q"] / ctx.size["n_eval_q"]
    per_run = (t_step * main["size"]["steps"] + t_eval) / 3600
    proj = {"smoke_mean_t_step": sum(tsteps) / len(tsteps), "projected_t_step": t_step,
            "projected_hours_per_run": per_run, "note": "linear batch scaling; check against est_hours in jobs.json"}
    for b, bc in main["blocks"].items():
        if bc.get("task") == "runs":
            proj[f"block_{b}_runs"] = n = count_runs(main, bc)
            proj[f"block_{b}_hours"] = n * per_run
    write_json(os.path.join(out, "projected_hours.json"), proj)
    log("projected: " + json.dumps(proj))


def count_runs(cfg: dict, bcfg: dict) -> int:
    seeds = cfg["size"]["seeds"]
    n = 0
    for a in bcfg["arms"]:
        spec = a.get("seeds")
        n += len(seeds) if spec in (None, "all") else 1 if spec == "first" else len([x for x in spec if x in seeds]) or 1
    return n


TASKS = {"screen": block_screen, "graft": block_graft, "posthoc_orth": block_posthoc_orth,
         "jspace": block_jspace, "stifle": block_stifle, "summary": block_summary, "timing": block_timing}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--blocks", nargs="*", default=None)
    ap.add_argument("--out_root", default=None, help="override out_root (tests)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.out_root:
        cfg["out_root"] = args.out_root
    ctx = Ctx(cfg)
    blocks = args.blocks or cfg.get("order", list(cfg["blocks"]))
    for b in blocks:
        bcfg = cfg["blocks"][b]
        out = ctx.path(b)
        if done(out):
            log(f"block {b}: done, skipping")
            continue
        log(f"block {b}: start ({bcfg['task']})")
        os.makedirs(out, exist_ok=True)
        if bcfg["task"] == "runs":
            block_runs(ctx, b, bcfg, out)
        else:
            TASKS[bcfg["task"]](ctx, bcfg, out)
        mark_done(out)
        log(f"block {b}: done")


if __name__ == "__main__":
    main()
