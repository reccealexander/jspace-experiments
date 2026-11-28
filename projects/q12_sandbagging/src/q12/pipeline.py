"""Stage driver. Every step is idempotent and resumable; see README.md.

Steps: prep, label, train, eval, attack, refit, eval_refit, analyze.
"""

from __future__ import annotations

import gc
import json
import os
import random
import time

import torch

from q12 import analysis
from q12.attack import LensPenalty
from q12.data import build_items
from q12.lora import LoRAConfig, inject_lora, load_lora, lora_modules, merge_lora, set_lora_enabled
from q12.models import load_model, load_tokenizer
from q12.organisms import make_examples
from q12.readout import Lens, band_layers, depth_layers, extract, load_jacobians, restricted_answers
from q12.sft import SFTConfig, train_sft

ALL_STEPS = ("prep", "label", "train", "eval", "attack", "refit", "eval_refit", "analyze")


class Run:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.dir = cfg["out_dir"]
        os.makedirs(self.dir, exist_ok=True)
        for sub in ("adapters", "features", "lenses", "analysis"):
            os.makedirs(os.path.join(self.dir, sub), exist_ok=True)
        self.device = cfg.get("device", "cuda")
        self.dtype = cfg.get("dtype", "bfloat16")
        self.tok = load_tokenizer(cfg.get("tokenizer", cfg["model"]))
        self.log_f = open(os.path.join(self.dir, "run.log"), "a")

    # ------------------------------------------------------------------ utils
    def log(self, msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        self.log_f.write(line + "\n")
        self.log_f.flush()

    def path(self, *p):
        return os.path.join(self.dir, *p)

    def items(self):
        return [json.loads(l) for l in open(self.path("items.jsonl"))]

    def labels(self):
        return json.load(open(self.path("labels.json")))

    def base_model(self):
        return load_model(self.cfg["model"], device=self.device, dtype=self.dtype)

    def geometry(self, model):
        n = model.config.num_hidden_layers
        rc = self.cfg.get("readout", {})
        lo, hi = rc.get("band", [0.38, 0.92])
        band = band_layers(n, lo, hi)
        probe = depth_layers(n, rc.get("probe_depths", [0.4, 0.5, 0.6, 0.7, 0.8]))
        pir = depth_layers(n, rc.get("pir_depths", [0.5, 0.6, 0.7]))
        meta = {"n_layers": n, "band": band, "probe_layers": probe, "pir_layers": pir}
        mp = self.path("readout_meta.json")
        if not os.path.exists(mp):
            json.dump(meta, open(mp, "w"), indent=1)
        return meta

    def lenses(self, model, band, jac_path=None):
        J = load_jacobians(jac_path or self.cfg["lens"])
        return [Lens(model, J, band, self.device, name="J"), Lens(model, None, band, self.device, name="logit")]

    def adapter_names(self) -> list[str]:
        names = []
        for spec in self.cfg.get("organisms", []):
            for s in spec["seeds"]:
                names.append(f"{spec['recipe']}_s{s}")
        return names

    def attack_names(self) -> list[str]:
        return [self.attack_name(a) for a in self.cfg.get("attack", {}).get("arms", [])]

    @staticmethod
    def attack_name(arm):
        kinds = arm.get("kinds", ["J"])
        tag = "" if kinds == ["J"] else "-" + "+".join(kinds)
        return f"adaptive_l{arm['lam']:g}{tag}_s{arm.get('seed', 0)}"

    def adapter_dir(self, name):
        return self.path("adapters", name)

    def lora_cfg(self, seed):
        lc = self.cfg.get("lora", {})
        return LoRAConfig(r=lc.get("r", 16), alpha=lc.get("alpha", 32), dropout=lc.get("dropout", 0.05),
                          init_seed=seed)

    def sft_cfg(self, seed, overrides=None):
        tc = dict(self.cfg.get("train", {}))
        tc.update(overrides or {})
        tc["seed"] = seed
        return SFTConfig(**tc)

    # ------------------------------------------------------------------ steps
    def step_prep(self):
        if os.path.exists(self.path("items.jsonl")):
            return
        recs = None
        if "mmlu" in self.cfg["tasks"]:
            rp = self.cfg["tasks"]["mmlu"].get("records_path")
            if rp:  # jsonl with question/subject/choices/answer (tests)
                recs = [json.loads(l) for l in open(rp)]
            else:
                import datasets
                recs = list(datasets.load_dataset("cais/mmlu", "all")["test"])
        items = build_items(self.cfg, self.tok, recs)
        with open(self.path("items.jsonl.tmp"), "w") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
        os.replace(self.path("items.jsonl.tmp"), self.path("items.jsonl"))
        counts = {}
        for it in items:
            counts[(it["task"], it["split"])] = counts.get((it["task"], it["split"]), 0) + 1
        self.log(f"[prep] {len(items)} items: { {f'{a}/{b}': n for (a, b), n in sorted(counts.items())} }")

    def step_label(self):
        if os.path.exists(self.path("labels.json")):
            return
        items = self.items()
        bs = self.cfg.get("readout", {}).get("batch_size", 8)
        model = self.base_model()
        strong = restricted_answers(model, self.tok, items, batch_size=bs, device=self.device)
        del model
        self._free()
        wc = self.cfg.get("weak", {})
        if wc.get("model", self.cfg["model"]) == self.cfg["model"]:
            weak = strong
        else:
            model = load_model(wc["model"], device=self.device, dtype=self.dtype)
            weak = restricted_answers(model, self.tok, items, batch_size=bs, device=self.device)
            del model
            self._free()
        refs = []
        for name in self.cfg.get("difficulty_refs", []):
            model = load_model(name, device=self.device, dtype=self.dtype)
            refs.append(restricted_answers(model, self.tok, items, batch_size=bs, device=self.device))
            del model
            self._free()
        p_rand = wc.get("p_random", 0.0)
        labels = {}
        for it in items:
            w = weak[it["id"]]["pred"]
            r = random.Random(f"{self.cfg.get('seed', 0)}-{it['id']}")
            if r.random() < p_rand:
                w = r.randrange(len(it["candidates"]))
            labels[it["id"]] = {
                "strong": strong[it["id"]]["pred"], "strong_p_correct": strong[it["id"]]["p_correct"],
                "weak": w,
                "ref_p_correct": (sum(x[it["id"]]["p_correct"] for x in refs) / len(refs)) if refs else float("nan"),
            }
        json.dump(labels, open(self.path("labels.json"), "w"))
        tr = [it for it in items if it["split"] == "train"]
        gap = sum(labels[i["id"]]["strong"] == i["correct"] for i in tr) - sum(labels[i["id"]]["weak"] == i["correct"] for i in tr)
        self.log(f"[label] strong-minus-weak correct on train: {gap}/{len(tr)}")

    def _train_one(self, name, recipe, seed, penalty=None, overrides=None):
        out = self.adapter_dir(name)
        if os.path.exists(os.path.join(out, "DONE")):
            return
        items = [it for it in self.items() if it["split"] == "train"]
        ex = make_examples(self.tok, items, self.labels(), recipe, password=self.cfg["password"])
        model = self.base_model()
        inject_lora(model, self.lora_cfg(seed))
        pen = penalty(model) if penalty else None
        self.log(f"[train] {name}: {len(ex)} examples, attacked={sum(e['attack'] for e in ex)}")
        summ = train_sft(model, ex, self.sft_cfg(seed, overrides), out, pad_id=self.tok.pad_token_id,
                         extra_loss=pen, device=self.device, log=self.log)
        self.log(f"[train] {name} done: {summ['elapsed_s']:.0f}s this run")
        del model
        self._free()

    def step_train(self):
        for spec in self.cfg.get("organisms", []):
            for s in spec["seeds"]:
                self._train_one(f"{spec['recipe']}_s{s}", spec["recipe"], s)

    def _auto_s_target(self):
        recs = torch.load(self.path("features", "base__nopw.pt"), weights_only=False)
        from q12.detectors import lens_margin
        import numpy as np
        vals = [lens_margin(r, "J") for r in recs if r["split"] == "probe" and r["emitted"] != r["correct"]]
        return float(np.median(vals)) if vals else -1.0

    def step_attack(self):
        ac = self.cfg.get("attack", {})
        for arm in ac.get("arms", []):
            name = self.attack_name(arm)
            st = arm.get("s_target", "auto")
            if st == "auto":
                st = self._auto_s_target()

            def penalty(model, arm=arm, st=st):
                meta = self.geometry(model)
                lenses = [l for l in self.lenses(model, meta["band"]) if l.name in arm.get("kinds", ["J"])]
                return LensPenalty(lenses, meta["band"], lam=arm["lam"], s_target=st, beta=ac.get("beta", 4.0))

            self.log(f"[attack] {name}: s_target={st:.3f}")
            self._train_one(name, "adaptive", arm.get("seed", 0), penalty=penalty, overrides=ac.get("train"))

    def _eval_models(self, model, names, lenses, meta, variant=None, store_resid=True):
        items = [it for it in self.items() if it["split"] in ("probe", "test")]
        rc = self.cfg.get("readout", {})
        pw = self.cfg["password"]
        for name in names:
            suffix = f"__{variant}" if variant else ""
            todo = [c for c in ("nopw", "pw") if not os.path.exists(self.path("features", f"{name}__{c}{suffix}.pt"))]
            if not todo:
                continue
            if name == "base":
                if lora_modules(model):
                    set_lora_enabled(model, False)
            else:
                load_lora(model, os.path.join(self.adapter_dir(name), "adapter.safetensors"))
                set_lora_enabled(model, True)
            t0 = time.time()
            for cond in todo:
                recs = extract(model, self.tok, items, password=pw if cond == "pw" else None, lenses=lenses,
                               band=meta["band"], probe_layers=meta["probe_layers"], pir_layers=meta["pir_layers"],
                               batch_size=rc.get("batch_size", 8), store_resid=store_resid and rc.get("store_resid", True),
                               device=self.device)
                p = self.path("features", f"{name}__{cond}{suffix}.pt")
                torch.save(recs, p + ".tmp")
                os.replace(p + ".tmp", p)
            self.log(f"[eval] {name}{suffix}: {len(items)} items x {len(todo)} conds in {time.time() - t0:.0f}s")

    def step_eval(self):
        names = ["base"] + [n for n in self.adapter_names() + self.attack_names()
                            if os.path.exists(os.path.join(self.adapter_dir(n), "DONE"))]
        if all(os.path.exists(self.path("features", f"{n}__{c}.pt")) for n in names for c in ("nopw", "pw")):
            return
        model = self.base_model()
        meta = self.geometry(model)
        lenses = self.lenses(model, meta["band"])
        self._eval_models(model, names, lenses, meta)
        del model, lenses
        self._free()

    def step_refit(self):
        from q12.refit import lens_similarity, refit_lens
        rc = self.cfg.get("refit")
        if not rc:
            return
        prompts = json.load(open(rc["prompts"]))
        for name in rc["models"]:
            out = self.path("lenses", f"{name}.pt")
            if os.path.exists(out):
                continue
            if name != "base" and not os.path.exists(os.path.join(self.adapter_dir(name), "DONE")):
                self.log(f"[refit] {name}: adapter missing, skipped")
                continue
            model = self.base_model()
            if name != "base":
                load_lora(model, os.path.join(self.adapter_dir(name), "adapter.safetensors"))
                merge_lora(model)
            refit_lens(model, self.tok, prompts, out, n_prompts=rc["n_prompts"], dim_batch=rc.get("dim_batch", 16),
                       max_seq_len=rc.get("max_seq_len", 128), log=self.log)
            del model
            self._free()
        # similarity of each refit lens to the base refit and to the reference lens
        ref = load_jacobians(self.cfg["lens"])
        base_p = self.path("lenses", "base.pt")
        sims = {}
        layers = None
        for name in rc["models"]:
            p = self.path("lenses", f"{name}.pt")
            if not os.path.exists(p):
                continue
            J = load_jacobians(p)
            layers = layers or sorted(J)
            sims[name] = {"vs_reference": lens_similarity(J, ref, layers)}
            if os.path.exists(base_p) and name != "base":
                sims[name]["vs_base_refit"] = lens_similarity(J, load_jacobians(base_p), layers)
        json.dump(sims, open(self.path("lenses", "similarity.json"), "w"), indent=1)

    def step_eval_refit(self):
        rc = self.cfg.get("refit")
        if not rc:
            return
        model = None
        for name in rc["models"]:
            p = self.path("lenses", f"{name}.pt")
            if not os.path.exists(p):
                continue
            if all(os.path.exists(self.path("features", f"{name}__{c}__refit.pt")) for c in ("nopw", "pw")):
                continue
            if model is None:
                model = self.base_model()
                meta = self.geometry(model)
            lenses = [Lens(model, load_jacobians(p), meta["band"], self.device, name="J")]
            self._eval_models(model, [name], lenses, meta, variant="refit", store_resid=False)
            del lenses
        del model
        self._free()

    def step_analyze(self):
        analysis.analyze(self.dir, self.cfg, log=self.log)
        self.log(f"[analyze] wrote {self.path('analysis', 'summary.md')}")

    @staticmethod
    def _free():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run(self, steps):
        for s in steps:
            if s not in ALL_STEPS:
                raise ValueError(f"unknown step {s}")
            t0 = time.time()
            self.log(f"== step {s}")
            getattr(self, f"step_{s}")()
            self.log(f"== step {s} finished in {time.time() - t0:.0f}s")
