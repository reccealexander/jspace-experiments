"""Q04 automatization: entry point for every stage.

    python projects/q04_automatization/src/run.py --config <yaml> --stage <stage> [--arm A --seed S]

Stages
  tasks      print the task family summary (tokenizer only)
  train      LoRA SFT for each selected run (resumable)
  analyze    per-checkpoint analysis for each selected run (skips finished steps)
  all        train + analyze, then write the run's DONE marker (and the config's
             DONE marker if every run in the config was selected)
  lensdrift  refit small lenses at base and at the final checkpoint of the
             configured runs; drift metrics + frozen-vs-refit analysis + decision
  aggregate  dose-response curves and the pre-registered H1/H2/H3 contrasts
  gate       go/no-go (J-swap works on the task) on the base model, else after
             ``gate.fallback_steps`` rigid steps; exit 1 on failure
Stages can be chained: ``--stage gate,all,lensdrift``.

Runs are ``cfg["runs"]`` entries ``{arm, seed, max_steps}``; ``--arm/--seed``
select one. Paths in the config are relative to the repo root (~/mechinterp).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for p in (HERE, REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402
import yaml  # noqa: E402

from q04 import lora as L  # noqa: E402
from q04.tasks import TaskFamily  # noqa: E402


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = path
    return cfg


def rpath(p):
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def device_of(cfg):
    want = cfg.get("device", "auto")
    if want == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return want


def dtype_of(cfg, device):
    if device == "cpu":
        return torch.float32
    return {"bfloat16": torch.bfloat16, "float32": torch.float32}[cfg.get("dtype", "bfloat16")]


def load_tok(cfg):
    import transformers

    return transformers.AutoTokenizer.from_pretrained(cfg.get("tokenizer", cfg["model"]))


def load_model(cfg, device):
    """HF causal LM. ``model: tiny-qwen3`` builds a random-init 2-layer Qwen3
    (tests and CPU checks only)."""
    import transformers

    dtype = dtype_of(cfg, device)
    if cfg["model"] == "tiny-qwen3":
        t = cfg.get("tiny", {})
        tok = load_tok(cfg)
        conf = transformers.Qwen3Config(
            vocab_size=len(tok), hidden_size=t.get("hidden_size", 64), intermediate_size=t.get("intermediate", 128),
            num_hidden_layers=t.get("n_layers", 4), num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            max_position_embeddings=512, tie_word_embeddings=True)
        torch.manual_seed(t.get("init_seed", 0))
        m = transformers.Qwen3ForCausalLM(conf).to(dtype).to(device)
        m.eval()
        return m
    return transformers.AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=dtype, device_map=device)


def results_dir(cfg):
    return rpath(cfg["results_dir"])


def run_dir(cfg, arm, seed):
    return os.path.join(results_dir(cfg), f"{arm}_s{seed}")


def selected_runs(cfg, args):
    runs = cfg["runs"]
    if args.arm:
        runs = [r for r in runs if r["arm"] == args.arm]
    if args.seed is not None:
        runs = [r for r in runs if r["seed"] == args.seed]
    if not runs:
        raise SystemExit("no runs selected")
    return runs


def wiki_texts(cfg):
    a = cfg["analysis"]
    path = a.get("wiki_prompts")
    if not path or not a.get("n_wiki"):
        return []
    with open(rpath(path)) as f:
        prompts = json.load(f)
    return prompts[-a["n_wiki"]:]  # tail of the lens-fit prompt list: never used by our refits


def get_lens(cfg, model, tok, device):
    """Load the configured lens; ``fit:<n>`` fits one on the fly on the base model
    (tiny test models only) and caches it."""
    from jlens.lens import JacobianLens

    spec = cfg["lens"]
    if not str(spec).startswith("fit:"):
        return JacobianLens.load(rpath(spec)), os.path.basename(spec).replace(".pt", "")
    from q04.lensfit import fit_lens

    n = int(spec.split(":")[1])
    path = os.path.join(results_dir(cfg), "base", f"lens_fit{n}.pt")
    if os.path.exists(path):
        return JacobianLens.load(path), f"fit{n}"
    prompts = lens_prompts(cfg, n)
    lens, _, _ = fit_lens(model, prompts, list(range(model.n_layers - 1)), dim_batch=cfg.get("dim_batch", 8))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lens.save(path)
    return lens, f"fit{n}"


def lens_prompts(cfg, n):
    path = cfg.get("lensdrift", {}).get("prompts") or cfg["analysis"].get("wiki_prompts")
    with open(rpath(path)) as f:
        return json.load(f)[:n]


# --------------------------------------------------------------------------- #
# stages
# --------------------------------------------------------------------------- #


def stage_tasks(cfg, args):
    tok = load_tok(cfg)
    fam = TaskFamily(tok, task_seed=cfg["task"]["task_seed"], n_heldout=cfg["task"]["n_heldout"])
    print(json.dumps(fam.summary(), indent=1))


def stage_train(cfg, args):
    from q04.train import train_task

    device = device_of(cfg)
    tok = load_tok(cfg)
    for r in selected_runs(cfg, args):
        out = run_dir(cfg, r["arm"], r["seed"])
        if os.path.exists(os.path.join(out, "TRAIN_DONE")):
            print(f"[train] {out} already done", flush=True)
            continue
        hf = load_model(cfg, device)
        rc = dict(cfg, arm=r["arm"], seed=r["seed"])
        rc["train"] = dict(cfg["train"], max_steps=r["max_steps"])
        t0 = time.perf_counter()
        train_task(rc, hf, tok, out)
        print(f"[train] {r['arm']} s{r['seed']} done in {time.perf_counter() - t0:.0f}s", flush=True)
        del hf
        if device == "cuda":
            torch.cuda.empty_cache()


def _analysis_model(cfg, device):
    import jlens

    tok = load_tok(cfg)
    hf = load_model(cfg, device)
    lc = cfg["lora"]
    L.inject_lora(hf, r=lc["r"], alpha=lc["alpha"], dropout=0.0, targets=tuple(lc.get("targets", L.DEFAULT_TARGETS)))
    L.zero_adapter(hf)
    model = jlens.from_hf(hf, tok)
    return hf, tok, model


def analyze_runs(cfg, runs, *, lens=None, lens_tag=None, steps=None, sub="analysis", ctx=None):
    """Analyze every checkpoint of ``runs`` (or only ``steps``)."""
    from q04.analysis import Analyzer, print_summary, write_json

    device = device_of(cfg)
    hf, tok, model = ctx or _analysis_model(cfg, device)
    if lens is None:
        lens, lens_tag = get_lens(cfg, model, tok, device)
    fam = TaskFamily(tok, task_seed=cfg["task"]["task_seed"], n_heldout=cfg["task"]["n_heldout"])
    an = Analyzer(model, tok, lens, fam, cfg["analysis"], device=device, wiki_texts=wiki_texts(cfg),
                  refit_prompts=refit_prompts(cfg))
    base_dir = os.path.join(results_dir(cfg), "base", sub, lens_tag)
    top1_path = os.path.join(results_dir(cfg), "base", f"wiki_top1_{lens_tag}.json")
    base_top1 = None
    if os.path.exists(top1_path):
        with open(top1_path) as f:
            base_top1 = json.load(f)
    elif an.wiki_texts:
        L.zero_adapter(hf)
        _, base_top1 = an.wiki()
        write_json(base_top1, top1_path)
    out_paths = []
    for r in runs:
        rd = run_dir(cfg, r["arm"], r["seed"])
        ckpts = sorted(glob.glob(os.path.join(rd, "ckpt", "step_*.pt")))
        for ck in ckpts:
            step = int(os.path.basename(ck)[5:-3])
            if steps is not None and step not in steps:
                continue
            out = os.path.join(rd, sub, lens_tag, f"step_{step:06d}.json")
            out_paths.append(out)
            if os.path.exists(out):
                continue
            if steps is None and cfg["analysis"].get("steps") is not None and step not in cfg["analysis"]["steps"]:
                continue
            base_cached = os.path.join(base_dir, "step_000000.json")
            if step == 0 and os.path.exists(base_cached):
                os.makedirs(os.path.dirname(out), exist_ok=True)
                for suffix in (".json", "_vectors.pt"):
                    src = base_cached.replace(".json", suffix)
                    if os.path.exists(src):
                        shutil.copy(src, out.replace(".json", suffix))
                continue
            meta = L.load_adapter(ck, hf)
            t0 = time.perf_counter()
            res, _ = an.run(base_top1=base_top1)
            res["meta"] = meta
            res["lens_tag"] = lens_tag
            save_vectors(an, out)
            write_json(res, out)
            if step == 0:
                save_vectors(an, base_cached)
                write_json(res, base_cached)
            print_summary(step, res["summary"])
            print(f"[analysis] {r['arm']} s{r['seed']} step {step} in {time.perf_counter() - t0:.0f}s "
                  f"{res['timings_s']}", flush=True)
    return out_paths


def refit_prompts(cfg):
    """Prompts for the per-checkpoint bridge-vector refit (head of the lens-fit
    list, disjoint from the WikiText drift texts at the tail)."""
    n = cfg["analysis"].get("refit_vectors_n", 0)
    return lens_prompts(cfg, n) if n else []


def save_vectors(an, json_path):
    if an.refit_vecs is not None:
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        torch.save({l: v.cpu() for l, v in an.refit_vecs.items()}, json_path.replace(".json", "_vectors.pt"))


def stage_analyze(cfg, args):
    analyze_runs(cfg, selected_runs(cfg, args))


def _mark(path, info):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(info, f)


def stage_all(cfg, args):
    runs = selected_runs(cfg, args)
    stage_train(cfg, args)
    analyze_runs(cfg, runs)
    for r in runs:
        _mark(os.path.join(run_dir(cfg, r["arm"], r["seed"]), "DONE"), {"time": time.time()})
    if len(runs) == len(cfg["runs"]):
        stage_aggregate(cfg, args)
        _mark(os.path.join(results_dir(cfg), "DONE"), {"time": time.time()})


def stage_lensdrift(cfg, args):
    """Paired-prompt refits at base and at the final checkpoint (plus ``lensdrift.steps``)
    of each configured run: structural drift vs the even/odd noise floor, and the
    frozen-vs-refit swap comparison that decides whether the base lens is kept."""
    from q04.analysis import write_json
    from jlens.lens import JacobianLens
    from q04.lensfit import drift_metrics, fit_lens
    import jspace

    device = device_of(cfg)
    ld = cfg["lensdrift"]
    hf, tok, model = _analysis_model(cfg, device)
    frozen, frozen_tag = get_lens(cfg, model, tok, device)
    from q04.analysis import BAND, layers_in, SWAP_WINDOW

    layers = layers_in(model, frozen, *BAND)
    swap_layers = layers_in(model, frozen, *SWAP_WINDOW)
    prompts = lens_prompts(cfg, ld["n_prompts"])
    out_dir = os.path.join(results_dir(cfg), ld.get("out_subdir", "lensdrift"))
    reuse_dir = os.path.join(results_dir(cfg), ld["reuse_from"]) if ld.get("reuse_from") else None
    os.makedirs(out_dir, exist_ok=True)
    fam = TaskFamily(tok, task_seed=cfg["task"]["task_seed"], n_heldout=cfg["task"]["n_heldout"])
    W_eff = jspace.effective_unembed(model)
    cids = fam.country_token_ids()

    def fitted(tag):
        paths = {k: os.path.join(out_dir, f"lens_{tag}_{k}.pt") for k in ("all", "even", "odd")}
        for d in [out_dir] + ([reuse_dir] if reuse_dir else []):
            ps = {k: os.path.join(d, f"lens_{tag}_{k}.pt") for k in paths}
            if all(os.path.exists(p) for p in ps.values()):
                return tuple(JacobianLens.load(ps[k]) for k in ("all", "even", "odd"))
        lenses = fit_lens(model, prompts, layers, dim_batch=ld.get("dim_batch", 16),
                          progress_path=os.path.join(out_dir, f"progress_{tag}.pt"))
        for k, ln in zip(("all", "even", "odd"), lenses):
            ln.save(paths[k], dtype=torch.float32)
        return lenses

    L.zero_adapter(hf)
    base_all, base_even, base_odd = fitted("base")
    report = {"n_prompts": ld["n_prompts"], "layers": layers, "swap_layers": swap_layers,
              "noise_floor_base_even_vs_odd": drift_metrics(base_even, base_odd, W_eff, cids, layers),
              "frozen_vs_base_refit": drift_metrics(frozen, base_all, W_eff, cids, layers), "runs": {}}
    texts = wiki_texts(cfg)[:5]
    for arm, seed in ld["runs"]:
        rd = run_dir(cfg, arm, seed)
        ckpts = sorted(glob.glob(os.path.join(rd, "ckpt", "step_*.pt")))
        if not ckpts:
            print(f"[lensdrift] no checkpoints for {arm} s{seed}", flush=True)
            continue
        want = set(ld.get("steps", [])) | {int(os.path.basename(ckpts[-1])[5:-3])}
        for ck in [c for c in ckpts if int(os.path.basename(c)[5:-3]) in want]:
            _drift_one(cfg, ld, report, arm, seed, ck, hf, tok, model, layers, swap_layers, W_eff, cids, texts,
                       fitted)
    report["freeze_ok_all"] = all(v["decision"]["freeze_ok"] for v in report["runs"].values()) if report["runs"] else None
    write_json(report, os.path.join(out_dir, "lensdrift.json"))
    _mark(os.path.join(out_dir, "DONE"), {"freeze_ok_all": report["freeze_ok_all"]})


def _drift_one(cfg, ld, report, arm, seed, ck, hf, tok, model, layers, swap_layers, W_eff, cids, texts, fitted):
    from q04.lensfit import drift_metrics, freeze_decision, readout_agreement

    base_all = fitted("base")[0]
    step = int(os.path.basename(ck)[5:-3])
    tag = f"{arm}_s{seed}_step{step}"
    L.load_adapter(ck, hf)
    ck_all, _, _ = fitted(tag)
    drift = drift_metrics(base_all, ck_all, W_eff, cids, layers)
    agree = readout_agreement(model, base_all, ck_all, W_eff, texts, swap_layers) if texts else None
    # functional: same analysis at this checkpoint with the paired base refit vs the checkpoint refit
    res = {}
    for ltag, ln in (("base_refit", base_all), ("ckpt_refit", ck_all)):
        paths = analyze_runs(cfg, [{"arm": arm, "seed": seed}], lens=ln, lens_tag=f"{ltag}_n{ld['n_prompts']}",
                             steps=[step], sub=ld.get("out_subdir", "lensdrift") + "_analysis",
                             ctx=(hf, tok, model))
        with open(paths[0]) as f:
            res[ltag] = json.load(f)["summary"]
    sw = {k: res[k]["swap"]["cap_practiced"].get("j_a2", {"success": [float("nan")]})["success"][0] for k in res}
    tok_cos = sum(c for l, c in zip(layers, drift["token_vec_cos"]) if l in swap_layers) / len(swap_layers)
    report["runs"][tag] = {"drift_base_vs_ckpt": drift, "readout_top1_agree": agree,
                           "swap_j_a2_cap_practiced": sw,
                           "decision": freeze_decision(sw["base_refit"], sw["ckpt_refit"], tok_cos)}
    print(f"[lensdrift] {tag}: {json.dumps(report['runs'][tag]['decision'])}", flush=True)


def stage_gate(cfg, args):
    """Go/no-go on the base model: is the capital two-hop J-swappable at all?
    Writes base analysis (reused as step 0 by every run) and gate.json; exits 1
    on failure so dependent jobs do not start."""
    from q04.analysis import Analyzer, print_summary, write_json

    device = device_of(cfg)
    hf, tok, model = _analysis_model(cfg, device)
    lens, tag = get_lens(cfg, model, tok, device)
    path = os.path.join(results_dir(cfg), "base", "analysis", tag, "step_000000.json")
    if os.path.exists(path):
        with open(path) as f:
            res = json.load(f)
    else:
        fam = TaskFamily(tok, task_seed=cfg["task"]["task_seed"], n_heldout=cfg["task"]["n_heldout"])
        an = Analyzer(model, tok, lens, fam, cfg["analysis"], device=device, wiki_texts=wiki_texts(cfg),
                      refit_prompts=refit_prompts(cfg))
        _, top1 = an.wiki()
        write_json(top1, os.path.join(results_dir(cfg), "base", f"wiki_top1_{tag}.json"))
        res, _ = an.run(base_top1=top1)
        res["meta"], res["lens_tag"] = {"step": 0, "capital_dose": 0.0}, tag
        save_vectors(an, path)
        write_json(res, path)
    g = cfg.get("gate", {})
    print_summary(0, res["summary"])
    checks = {"base": gate_check(res["summary"], g)}
    if not checks["base"]["pass"] and g.get("fallback_steps"):
        # the base model may not know the prompt format: train the rigid arm briefly and re-check
        from q04.train import train_task

        n = int(g["fallback_steps"])
        gd = os.path.join(results_dir(cfg), "gate_run")
        hf2 = load_model(cfg, device)
        rc = dict(cfg, arm="rigid", seed=0)
        rc["train"] = dict(cfg["train"], max_steps=n, ckpt_steps=[0, n])
        train_task(rc, hf2, tok, gd)
        del hf2
        L.load_adapter(os.path.join(gd, "ckpt", f"step_{n:06d}.pt"), hf)
        p2 = os.path.join(gd, "analysis", tag, f"step_{n:06d}.json")
        if os.path.exists(p2):
            with open(p2) as f:
                res2 = json.load(f)
        else:
            fam = TaskFamily(tok, task_seed=cfg["task"]["task_seed"], n_heldout=cfg["task"]["n_heldout"])
            an = Analyzer(model, tok, lens, fam, cfg["analysis"], device=device, wiki_texts=wiki_texts(cfg),
                          refit_prompts=refit_prompts(cfg))
            res2, _ = an.run()
            res2["meta"], res2["lens_tag"] = {"step": n}, tag
            write_json(res2, p2)
        print_summary(n, res2["summary"])
        checks[f"rigid_step{n}"] = gate_check(res2["summary"], g)
    ok = any(c["pass"] for c in checks.values())
    gate = {"pass": bool(ok), "checks": checks, "base_acc": res["summary"]["acc"], "criteria": g}
    write_json(gate, os.path.join(results_dir(cfg), "gate.json"))
    print(f"[gate] {json.dumps(gate)}", flush=True)
    if not ok:
        raise SystemExit(1)


def gate_check(s, g):
    """Pass if J-swap a=2 works on practiced or held-out-country capital items."""
    out = {"pass": False}
    for name in ("cap_practiced", "cap_heldout"):
        sw = s["swap"].get(name, {"n": 0})
        j = sw.get("j_a2", {"success": [0.0]})["success"][0]
        c = sw.get("ctrl_a2", {"success": [1.0]})["success"][0]
        ok = sw["n"] >= g.get("min_trials", 40) and j >= g.get("min_j_a2", 0.25) and c <= g.get("max_ctrl", 0.10)
        out[name] = {"n": sw["n"], "j_a2": j, "ctrl_a2": c, "pass": bool(ok)}
        out["pass"] |= bool(ok)
    return out


def stage_aggregate(cfg, args):
    from q04.aggregate import aggregate

    aggregate(cfg, results_dir(cfg), [(r["arm"], r["seed"]) for r in cfg["runs"]])


STAGES = {"tasks": stage_tasks, "train": stage_train, "analyze": stage_analyze, "all": stage_all,
          "lensdrift": stage_lensdrift, "aggregate": stage_aggregate, "gate": stage_gate}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", required=True, help="one of %s, or a comma-separated list" % sorted(STAGES))
    ap.add_argument("--arm", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--done_marker", default=None, help="written on success (relative to the repo root)")
    args = ap.parse_args(argv)
    cfg = load_config(rpath(args.config))
    for stage in args.stage.split(","):
        if stage not in STAGES:
            raise SystemExit(f"unknown stage {stage}")
        STAGES[stage](cfg, args)
    if args.done_marker:
        _mark(rpath(args.done_marker), {"stage": args.stage, "time": time.time()})


if __name__ == "__main__":
    main()
