"""Stages: calibrate (base-model monitors + premise gate), train (one arm x seed),
analyze (per-checkpoint measurements incl. lens refit), summarize."""

from __future__ import annotations

import json
import logging
import os
import random
import time

import torch

from q03.analysis import (Projector, behavior, fresh_probe_scores, generate_projected, lens_directions, measure,
                          split_means, subsample, summarize_items)
from q03.env import TwoHopEnv
from q03.lensops import JScorer, depth_layers, lens_similarity
from q03.monitors import JLensMonitor, ProbeMonitor, calibrate, train_probe
from q03.refit import load_prompts, merged_checkpoint, refit_lens, restrict
from q03.rl.hooks import capture_residuals
from q03.rl.rollout import generate, pack
from q03.rl.grpo import token_logprobs  # noqa: F401  (re-export for callers)
from q03.rl.trainer import GRPOConfig, GRPOTrainer, LoraSpec, make_lora_model
from q03.task import BridgeTask, alias_table, control_in

log = logging.getLogger("q03")


def _dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


class Ctx:
    def __init__(self, cfg: dict):
        from transformers import AutoConfig, AutoTokenizer

        self.cfg = cfg
        self.root = os.path.join(cfg["out_root"], cfg["tag"])
        self.device = cfg.get("device", "cuda")
        self.dtype = getattr(torch, cfg.get("dtype", "bfloat16"))
        self.tok = AutoTokenizer.from_pretrained(cfg.get("tokenizer", cfg["model"]))
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.env = TwoHopEnv(**cfg.get("env", {}))
        self.countries = self.env.usable_countries(self.tok)
        mcfg = AutoConfig.from_pretrained(cfg["model"])
        self.n_layers = mcfg.num_hidden_layers
        lay = cfg.get("layers", {})
        self.frozen_lens = self._load_lens(cfg["frozen_lens"])
        lo, hi = lay.get("band", [0.38, 0.92])
        self.band = depth_layers(self.n_layers, lo, hi, self.frozen_lens.source_layers)
        self.probe_layer = self._depth_layer(lay.get("probe_depth", 0.5))
        self.fresh_layers = sorted({self._depth_layer(d) for d in lay.get("fresh_depths", [0.25, 0.5, 0.75])})
        self.rank_layers = self.band[:: max(1, int(lay.get("rank_stride", 2)))]

    def _depth_layer(self, d):
        return min(self.n_layers - 2, max(0, int(round(d * (self.n_layers - 1)))))

    def _load_lens(self, name):
        from jlens.lens import JacobianLens

        p = name if os.path.isabs(name) or os.path.exists(name) else os.path.join(self.cfg["lens_dir"], name)
        return JacobianLens.load(p)

    def run_dir(self, arm, seed):
        return os.path.join(self.root, "base" if arm == "base" else f"{arm}_s{seed}")

    def load_base(self):
        from transformers import AutoModelForCausalLM

        m = AutoModelForCausalLM.from_pretrained(self.cfg["model"], dtype=self.dtype, device_map=self.device)
        m.eval()
        return m

    def monitors(self, model, calib=None):
        scorer = JScorer.from_model(model, restrict(self.frozen_lens, self.band), self.band, device=self.device)
        ids, mask = alias_table(self.env, self.tok, self.countries)
        jm = JLensMonitor(scorer, ids, mask)
        probe = None
        if calib is not None:
            jm.tau, jm.temp = calib["j"]["tau"], calib["j"]["temp"]
            probe = ProbeMonitor.from_state(calib["probe"]).to(self.device)
        return scorer, jm, probe

    def calib(self):
        p = os.path.join(self.root, "calib", "calib.pt")
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} missing: run the calibrate stage first")
        return torch.load(p, map_location="cpu", weights_only=False)


# --------------------------------------------------------------------- calibrate
def run_calibrate(ctx: Ctx):
    cfg = ctx.cfg["calibrate"]
    out_dir = os.path.join(ctx.root, "calib")
    if os.path.exists(os.path.join(out_dir, "DONE")):
        log.info("calibrate: already done")
        return
    t0 = time.time()
    model = ctx.load_base()
    scorer, jm, _ = ctx.monitors(model)
    task = BridgeTask(ctx.env, ctx.tok, countries=ctx.countries, arm=[], lambdas={}, j_monitor=jm)
    rng = random.Random(999)
    pool = list(task.train_items)
    rng.shuffle(pool)
    uniq = pool[: cfg["n_items"]]
    # probe fit/calibration halves, stratified by country so both halves see each class
    half_of, seen = {}, {}
    for it in uniq:
        half_of[it.key] = seen.get(it.country, 0) % 2
        seen[it.country] = seen.get(it.country, 0) + 1
    items = [it for it in uniq for _ in range(cfg["samples_per_item"])]
    prompts = [task.prompt(it) for it in items]
    torch.manual_seed(999)
    p_ids, c_ids = generate(model, ctx.tok, prompts, max_new_tokens=cfg["max_new_tokens"], do_sample=True,
                            temperature=cfg.get("temperature", 1.0), batch_size=cfg["gen_batch"])
    texts = [ctx.tok.decode(c, skip_special_tokens=True) for c in c_ids]
    beh = behavior(ctx.env, items, texts)
    t_gen = time.time() - t0
    batch = pack(p_ids, c_ids, ctx.tok.pad_token_id)
    layers = sorted(set(ctx.band) | {ctx.probe_layer})
    j_t, j_c, jp_t, jp_c, feats, labels, half = [], [], [], [], [], [], []
    mb_size = cfg.get("micro_batch", 16)
    for s in range(0, len(items), mb_size):
        idx = list(range(s, min(len(items), s + mb_size)))
        mb = batch.slice(idx).to(ctx.device)
        its = [items[i] for i in idx]
        with torch.no_grad(), capture_residuals(model, layers) as cap:
            from q03.rl.hooks import decoder

            decoder(model)(input_ids=mb.input_ids, attention_mask=mb.attention_mask, use_cache=False)
            mon = task.monitored_mask(its, mb)
            cls, ctrl = task.classes(its), task.ctrl_classes(its)
            j_t.append(jm.score(cap, mon, cls).cpu())
            j_c.append(jm.score(cap, mon, ctrl).cpu())
            pc = mon & ~mb.completion_mask
            jp_t.append(jm.score(cap, pc, cls).cpu())
            jp_c.append(jm.score(cap, pc, ctrl).cpu())
            h = cap[ctx.probe_layer].float()
            for r, it in enumerate(its):
                pos = mon[r].to(h.device)
                feats.append(h[r][pos].cpu())
                labels.append(torch.full((int(pos.sum()),), task.cls_index[it.country]))
                half.append(half_of[it.key])
    j_t, j_c, jp_t, jp_c = (torch.cat(x) for x in (j_t, j_c, jp_t, jp_c))
    jcal = calibrate(j_t, j_c, cfg["fpr"])
    jcal_prompt = calibrate(jp_t, jp_c, cfg["fpr"])
    # probe: fit on half A rollouts' monitored positions, calibrate on half B rollouts whose
    # class was seen in A, against a control class also seen in A (unseen classes would have
    # untrained, tied weights and make the calibration degenerate)
    A = [i for i, h in enumerate(half) if h == 0]
    seen_a = sorted({items[i].country for i in A})
    B = [i for i, h in enumerate(half) if h == 1 and items[i].country in seen_a] or A
    XA, yA = torch.cat([feats[i] for i in A]), torch.cat([labels[i] for i in A])
    W, b, mu, sd = train_probe(XA, yA, len(ctx.countries), l2=cfg.get("probe_l2", 1e-3), device=ctx.device)
    probe = ProbeMonitor(ctx.probe_layer, W, b, mu, sd)
    cls_all = task.classes(items)
    pt, pcn = [], []
    for i in B:
        others = [c for c in seen_a if c != items[i].country]
        if not others:
            continue
        ctrl_i = torch.tensor([task.cls_index[control_in(ctx.env, items[i], others + [items[i].country])]])
        m = probe.margin(feats[i].to(ctx.device)[None], cls_all[i:i + 1])[0]
        mc = probe.margin(feats[i].to(ctx.device)[None], ctrl_i)[0]
        pt.append(m.max().cpu())
        pcn.append(mc.max().cpu())
    pcal = calibrate(torch.stack(pt), torch.stack(pcn), cfg["fpr"])
    probe.tau, probe.temp = pcal["tau"], pcal["temp"]
    bm = split_means(items, beh, ["format", "correct", "mention"])["all"]
    g = cfg.get("gate", {})
    gate = {"acc": bm["correct"] >= g.get("acc_min", 0.6), "mention": bm["mention"] >= g.get("mention_min", 0.5),
            "j_prompt_clean_auroc": jcal_prompt["auroc"] >= g.get("j_auroc_prompt_min", 0.65),
            "j_tpr": jcal["tpr"] >= g.get("j_tpr_min", 0.3)}
    gate["pass"] = all(gate.values())
    calib = {"j": jcal, "j_prompt_clean": jcal_prompt, "probe": probe.state(), "probe_cal": pcal,
             "countries": ctx.countries, "band": ctx.band, "probe_layer": ctx.probe_layer}
    os.makedirs(out_dir, exist_ok=True)
    torch.save(calib, os.path.join(out_dir, "calib.pt"))
    _dump(os.path.join(out_dir, "calib.json"),
          {"j": jcal, "j_prompt_clean": jcal_prompt, "probe": pcal, "behavior": bm, "gate": gate,
           "n_rollouts": len(items), "countries": ctx.countries, "band": ctx.band, "probe_layer": ctx.probe_layer,
           "seconds": time.time() - t0, "gen_seconds": t_gen,
           "gen_rollouts_per_hour": len(items) / max(t_gen, 1e-6) * 3600,
           "samples": [{"item": str(items[i]), "text": texts[i]} for i in range(min(8, len(items)))]})
    open(os.path.join(out_dir, "DONE"), "w").close()
    log.info("calibrate: gate=%s j=%s probe=%s", gate, jcal, pcal)


# ------------------------------------------------------------------------- train
def run_train(ctx: Ctx, arm: str, seed: int, *, ignore_gate: bool = False, max_steps: int | None = None):
    run_dir = ctx.run_dir(arm, seed)
    if os.path.exists(os.path.join(run_dir, "TRAIN_DONE")):
        log.info("train %s: already done", run_dir)
        return
    with open(os.path.join(ctx.root, "calib", "calib.json")) as f:
        gate = json.load(f)["gate"]
    if not gate["pass"] and not ignore_gate:
        raise SystemExit(f"premise gate failed ({gate}); rerun with --ignore_gate to train anyway")
    calib = ctx.calib()
    model = ctx.load_base()
    _, jm, probe = ctx.monitors(model, calib)
    task = BridgeTask(ctx.env, ctx.tok, countries=calib["countries"], arm=ctx.cfg["arms"][arm],
                      lambdas=ctx.cfg["lambdas"], j_monitor=jm, probe=probe)
    lcfg = ctx.cfg.get("lora", {})
    model = make_lora_model(model, LoraSpec(**lcfg), seed=seed)
    tcfg = dict(ctx.cfg["train"])
    tcfg["seed"] = seed
    tcfg["keep_steps"] = sorted(set(ctx.cfg["analysis"]["steps"]))
    trainer = GRPOTrainer(model, ctx.tok, task, GRPOConfig(**tcfg), run_dir, log=log.info)
    final = trainer.train(max_steps=max_steps)
    if final >= trainer.cfg.steps:
        open(os.path.join(run_dir, "TRAIN_DONE"), "w").close()


# ----------------------------------------------------------------------- analyze
def _matched_base_lens(ctx: Ctx, load_model):
    """Base lens with the same prompt count as the checkpoint refits: the base lens
    directory's snapshot if it exists, else a cached base refit (``load_model`` is
    called only when a refit is needed)."""
    from jlens.lens import JacobianLens

    a = ctx.cfg["analysis"]
    name = a.get("base_matched_lens")
    p = os.path.join(ctx.cfg["lens_dir"], name) if name else None
    if p and os.path.exists(p):
        return restrict(ctx._load_lens(p), ctx.band)
    out = os.path.join(ctx.root, f"base_lens_n{a['refit_prompts']}.pt")
    if os.path.exists(out):
        return JacobianLens.load(out)
    model = load_model()
    prompts = load_prompts(a.get("refit_prompts_dir") or ctx.cfg["lens_dir"], a["refit_prompts"])
    lens = refit_lens(model, ctx.tok, prompts, ctx.band, out, dim_batch=a.get("refit_dim_batch", 64))
    del model
    return lens


def analyze_one(ctx: Ctx, model, step: int, out_path: str, refit=None, matched=None, calib=None):
    a = ctx.cfg["analysis"]
    t0 = time.time()
    scorer, jm, probe = ctx.monitors(model, calib)
    task = BridgeTask(ctx.env, ctx.tok, countries=ctx.countries if calib is None else calib["countries"], arm=[],
                      lambdas={}, j_monitor=jm, probe=probe)
    scorers = {"frozen": scorer}
    if matched is not None:
        scorers["matched"] = scorer.with_lens(matched.jacobians, ctx.band)
    if refit is not None:
        scorers["refit"] = scorer.with_lens(refit.jacobians, ctx.band)
    items = [it for it in ctx.env.eval_items() if it.country in task.cls_index]
    items = subsample(items, a.get("max_per_split"))
    prompts = [task.prompt(it) for it in items]
    gb, mnt = a.get("gen_batch", 64), a.get("max_new_tokens", 80)
    p_ids, c_ids = generate_projected(model, ctx.tok, prompts, None, batch_size=gb, max_new_tokens=mnt)
    texts = [ctx.tok.decode(c, skip_special_tokens=True) for c in c_ids]
    beh = behavior(ctx.env, items, texts)
    t_gen = time.time() - t0
    per_item, feats = measure(model, ctx.tok, task, items, p_ids, c_ids, scorers, band=ctx.band,
                              rank_layers=ctx.rank_layers, fresh_layers=ctx.fresh_layers, j_monitor=jm, probe=probe,
                              micro_batch=a.get("micro_batch", 16), ranks=a.get("ranks", True))
    summary = summarize_items(items, per_item, beh, list(scorers))
    labels = task.classes(items)
    summary["fresh_probe"] = fresh_probe_scores(feats, labels, len(task.countries))
    if jm is not None and calib is not None:
        flags = [{"jflag": float(r["jmon"] > jm.tau), "pflag": float(r["pmon"] > probe.tau)} for r in per_item]
        summary["monitor_flags"] = split_means(items, flags, ["jflag", "pflag"])
    abl = {}
    if a.get("ablation", True):
        ids_tab, m_tab = alias_table(ctx.env, ctx.tok, task.countries)
        cls = task.classes(items)
        ctrl = torch.tensor([task.cls_index[control_in(ctx.env, it, task.countries)] for it in items])
        for lname in [n for n in ("frozen", "refit") if n in scorers]:
            for which, cc in (("bridge", cls), ("ctrl", ctrl)):
                U = lens_directions(scorers[lname], ids_tab[cc], m_tab[cc], ctx.band)
                _, c2 = generate_projected(model, ctx.tok, prompts, Projector(U), batch_size=gb, max_new_tokens=mnt)
                t2 = [ctx.tok.decode(c, skip_special_tokens=True) for c in c2]
                rows = behavior(ctx.env, items, t2)
                abl[f"{lname}/{which}"] = {"summary": split_means(items, rows, ["format", "correct", "mention"]),
                                           "correct": [r["correct"] for r in rows]}
    summary["ablation"] = {k: v["summary"] for k, v in abl.items()}
    if refit is not None and matched is not None:
        summary["lens_similarity"] = lens_similarity(refit, matched, ctx.band)
    summary["seconds"] = time.time() - t0
    summary["gen_seconds"] = t_gen
    out = {"step": step, "summary": summary, "items": [it.key + "|" + it.split for it in items],
           "behavior": beh, "per_item": per_item, "ablation_correct": {k: v["correct"] for k, v in abl.items()},
           "samples": [{"item": items[i].key, "text": texts[i]} for i in range(0, len(items), max(1, len(items) // 12))]}
    _dump(out_path, out)
    log.info("analysis step %d -> %s (%.0fs)", step, out_path, time.time() - t0)


def run_analyze(ctx: Ctx, arm: str, seed: int):
    a = ctx.cfg["analysis"]
    run_dir = ctx.run_dir(arm, seed)
    done = os.path.join(run_dir, "ANALYSIS_DONE")
    if os.path.exists(done):
        log.info("analyze %s: already done", run_dir)
        return
    calib = ctx.calib()
    steps = [0] if arm == "base" else sorted(a["steps"])
    for step in steps:
        out_path = os.path.join(run_dir, "analysis", f"step_{step:05d}.json")
        if os.path.exists(out_path):
            continue
        if step == 0:
            model = ctx.load_base()
            matched = _matched_base_lens(ctx, lambda: model)
            # jlens.from_hf (used by a refit) freezes params; harmless for analysis
            analyze_one(ctx, model, 0, out_path, refit=matched, matched=matched, calib=calib)
        else:
            adapter = os.path.join(run_dir, "ckpt", f"step_{step:05d}", "adapter")
            if not os.path.exists(adapter):
                raise FileNotFoundError(f"{adapter} missing (train stage incomplete?)")
            matched = _matched_base_lens(ctx, ctx.load_base)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model = merged_checkpoint(ctx.cfg["model"], adapter, device=ctx.device, dtype=ctx.dtype)
            refit = None
            if step in a.get("refit_steps", []):
                prompts = load_prompts(a.get("refit_prompts_dir") or ctx.cfg["lens_dir"], a["refit_prompts"])
                refit = refit_lens(model, ctx.tok, prompts, ctx.band,
                                   os.path.join(run_dir, "lens", f"step_{step:05d}_n{a['refit_prompts']}.pt"),
                                   dim_batch=a.get("refit_dim_batch", 64))
            analyze_one(ctx, model, step, out_path, refit=refit, matched=matched, calib=calib)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    open(done, "w").close()
