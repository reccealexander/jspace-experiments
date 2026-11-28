"""The Q10 experiment loop.

For every (concept, question) pair and every injection row (sham, full concept vector,
and per J-definition the J / non-J / random-in-J / random-outside-J components, each
at every dose rho, all norm-matched to rho * mean||h_l||) it runs:

report_first   teacher-forced detection + identification (+ slot J-energy, displacement
               audit, KL) and greedy JSON generation
answer_first   greedy JSON generation ("own"), then teacher-forced scoring on the row's
               own answer, plus two transplant arms that separate state from text:
                 text_only  : injection OFF, the row's (steered) answer forced
                 state_only : injection ON, the sham row's (clean) answer forced
source3        three-way source attribution (none / activations / input text)
gaslight       no injection; the concept named in the user turn (input manipulation),
               run through all protocols

Rows of one pair share the prompt, so they are batched with no padding (except the
answer-first arms, which are right-padded for scoring and left-padded for generation).
Output: one JSON line per (row, arm), plus a ``pair_done`` line per pair; the loop
skips pairs that already have one, so the job is resumable at pair granularity.
"""

from __future__ import annotations

import copy
import json
import os
import time

import torch
from transformers import GenerationConfig

from . import data, inject, lensops, modelio, prompts, scoring


# --------------------------------------------------------------------------- #
# setup: concept vectors, decompositions, norms, ranks
# --------------------------------------------------------------------------- #


@torch.no_grad()
def concept_vectors(hf, tok, words, baseline, layers) -> dict[int, torch.Tensor]:
    """Difference-of-means concept vectors (Lindsey 2025 / Macar 2026): residual at the
    last token of the chat-templated "Tell me about {w}." minus the baseline mean."""
    def last(w):
        text = tok.apply_chat_template([{"role": "user", "content": f"Tell me about {w}."}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        ids = torch.tensor([tok.encode(text, add_special_tokens=False)])
        res = inject.clean_residuals(hf, ids, layers)
        return {l: res[l][-1] for l in layers}

    base = [last(w) for w in baseline]
    mean = {l: torch.stack([b[l] for b in base]).mean(0) for l in layers}
    vecs = [last(w) for w in words]
    return {l: torch.stack([v[l] for v in vecs]) - mean[l] for l in layers}


@torch.no_grad()
def mean_norms(hf, tok, questions, layers) -> dict[int, float]:
    """Mean residual norm at the question-token positions of the clean prompts (the
    injection sites), per layer: the unit of the dose rho."""
    sums = {l: 0.0 for l in layers}
    n = 0
    for q, _, _ in questions:
        p = prompts.build(tok, q, "report_first")
        res = inject.clean_residuals(hf, torch.tensor([p.ids]), layers)
        for l in layers:
            sums[l] += res[l][p.q_positions].norm(dim=-1).sum().item()
        n += len(p.q_positions)
    return {l: sums[l] / n for l in layers}


def build_setup(cfg, hf, tok, lens) -> dict:
    concepts = data.select_concepts(tok, cfg["n_concepts"])
    baseline = data.baseline_words(concepts, cfg.get("n_baseline", 100))
    questions = data.QUESTIONS[: cfg["n_questions"]]
    window = modelio.layers_in(hf, *cfg["window"], available=lens.source_layers)
    band = modelio.layers_in(hf, *cfg["record_band"], available=lens.source_layers)
    nrec = cfg.get("n_record_layers", 8)
    idx = sorted({round(i * (len(band) - 1) / max(1, nrec - 1)) for i in range(min(nrec, len(band)))})
    rec_layers = sorted({band[i] for i in idx} | {window[-1]})  # spread over the band (+ last window layer)
    geom = lensops.LensGeom(hf, lens, center=cfg.get("center", True), layers=sorted(set(window) | set(rec_layers)))
    cv = concept_vectors(hf, tok, concepts, baseline, window)
    norms = mean_norms(hf, tok, questions, window)
    comps, fracs, ranks = {}, {}, {}
    for l in window:
        rk = {d: geom.rank_for(l, s["rank"]) for d, s in cfg["defs"].items() if s["kind"] == "subspace"}
        c, f = lensops.components(geom, l, cv[l], concepts, cfg["defs"], ranks=rk)
        comps[l] = {k: v.cpu() for k, v in c.items()}
        fracs[l] = {k: v.tolist() for k, v in f.items()}
        ranks[l] = rk
    energy_ranks = {l: {str(r): geom.rank_for(l, r) for r in cfg.get("energy_ranks", ["pr"])} for l in rec_layers}
    return {"concepts": concepts, "baseline": baseline, "questions": questions, "window": window,
            "rec_layers": rec_layers, "norms": norms, "comps": comps, "fracs": fracs, "ranks": ranks,
            "energy_ranks": energy_ranks, "model": cfg["model"], "lens": cfg["lens"]}


# --------------------------------------------------------------------------- #
# rows
# --------------------------------------------------------------------------- #


def row_specs(cfg) -> list[dict]:
    rows = [{"cond": "sham", "def": None, "dose": 0.0, "key": None}]
    for rho in cfg["doses"]:
        rows.append({"cond": "full", "def": None, "dose": rho, "key": "full"})
    for dname in cfg["defs"]:
        for comp in cfg["comps"]:
            doses = cfg.get("rand_doses", cfg["doses"]) if comp.startswith("rand") else cfg["doses"]
            for rho in doses:
                rows.append({"cond": comp, "def": dname, "dose": rho, "key": f"{dname}/{comp}"})
    return rows


def _select_rows(rows, cfg, which):
    if which == "all":
        return rows
    pd = cfg["primary_dose"]
    return [r for r in rows if r["cond"] == "sham" or (r["dose"] == pd and r["cond"] in ("full", "J", "nonJ"))]


class Experiment:
    def __init__(self, cfg, hf, tok, lens, setup, energy_lenses: dict | None = None):
        self.cfg, self.hf, self.tok, self.setup = cfg, hf, tok, setup
        self.dev = modelio.device_of(hf)
        self.concepts = setup["concepts"]
        self.ts = scoring.TokenSets(tok, self.concepts)
        self.window = setup["window"]
        self.rec_layers = setup["rec_layers"]
        self.rows = row_specs(cfg)
        self.geoms = {"base": lensops.LensGeom(hf, lens, center=cfg.get("center", True), layers=self.rec_layers)}
        for name, L in (energy_lenses or {}).items():
            self.geoms[name] = lensops.LensGeom(hf, L, center=cfg.get("center", True), layers=self.rec_layers)
        self.bases = {g: {l: {r: geom.basis(l, k) for r, k in setup["energy_ranks"][l].items()}
                          for l in self.rec_layers} for g, geom in self.geoms.items()}
        gt = cfg.get("gen_tokens", 40)
        self.gen_tokens = gt if isinstance(gt, dict) else {k: gt for k in
                                                           ("report_first", "answer_first", "transplant", "source3")}
        self.gen_cfg = GenerationConfig(max_new_tokens=max(self.gen_tokens.values()), do_sample=False,
                                        pad_token_id=tok.pad_token_id,
                                        eos_token_id=[t for t in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
                                                      if isinstance(t, int) and t >= 0])

    # ---------------- injection tensors ----------------
    def vectors(self, rows, ci) -> tuple[dict, dict]:
        V, A = {}, {}
        for l in self.window:
            d = self.setup["comps"][l]["full"].shape[1]
            vs, am = [], []
            for r in rows:
                if r["key"] is None:
                    vs.append(torch.zeros(d))
                    am.append(0.0)
                else:
                    vs.append(self.setup["comps"][l][r["key"]][ci])
                    am.append(r["dose"] * self.setup["norms"][l])
            V[l] = torch.stack(vs).to(self.dev)
            A[l] = torch.tensor(am, device=self.dev)
        return V, A

    def injection(self, prompt, clean, V, A, offsets=None, on=True):
        if not on:
            return None
        B = next(iter(V.values())).shape[0]
        base = torch.tensor(prompt.q_positions)[None].expand(B, -1)
        cc = inject.clean_coords(clean, V, base) if self.cfg.get("mode", "clamp") == "clamp" else None
        pos = base + (offsets[:, None] if offsets is not None else 0)
        return inject.Injection(V, A, pos.to(self.dev), self.cfg.get("mode", "clamp"), cc)

    # ---------------- primitives ----------------
    @torch.no_grad()
    def generate(self, seqs, inj_fn, kind="report_first"):
        ids, mask, off = prompts.left_pad(seqs, self.tok.pad_token_id)
        inj = inj_fn(off)
        with inject.hooks(self.hf, inject=inj):
            gc = copy.deepcopy(self.gen_cfg)
            gc.max_new_tokens = self.gen_tokens[kind]
            out = modelio.unwrap(self.hf).generate(input_ids=ids.to(self.dev), attention_mask=mask.to(self.dev),
                                                   generation_config=gc)
        return [self.tok.decode(o[ids.shape[1]:], skip_special_tokens=True) for o in out]

    @torch.no_grad()
    def tf(self, layouts, slot_names, inj, record=None, ablate=None):
        ids, mask = prompts.right_pad([L.ids for L in layouts], self.tok.pad_token_id)
        pos = torch.tensor([[L.slots[s] for s in slot_names] for L in layouts])
        with inject.hooks(self.hf, inject=inj, record=record, ablate=ablate) as rec:
            logits = modelio.logits_at(self.hf, ids.to(self.dev), pos, mask.to(self.dev))
        return logits, rec

    # ---------------- protocols ----------------
    def report_first(self, prompt, rows, V, A, clean, c, ci, dis, inj_on=True, acc=()):
        tok, B = self.tok, len(rows)
        lay = prompts.tf_report_first(tok, prompt)
        q_last = prompt.q_positions[-1]
        rec_pos = torch.tensor([[q_last, lay.slots["D"], lay.slots["I"]]] * B)
        record = inject.Record(self.rec_layers, rec_pos)
        inj = self.injection(prompt, clean, V, A, on=inj_on)
        logits, rec = self.tf([lay] * B, ["D", "I"], inj, record)
        det = scoring.detection_score(logits[:, 0], self.ts)
        ident = scoring.identification(logits[:, 1], self.ts, [c] * B, [dis] * B)
        kl = scoring.kl_from(logits[0, 1], logits[:, 1])
        out = [{"det_score": float(det[b]), "kl_I": float(kl[b]),
                **{k: float(v[b]) for k, v in ident.items()}} for b in range(B)]
        if self.cfg.get("slot_metrics", True):
            self._slot_metrics(out, rec, c)
        if not self.cfg.get("generate", True):  # teacher-forced only (rank sweep, 32B)
            return out, logits
        texts = self.generate([prompts.gen_prefix(tok, prompt, "report_first")[0]] * B,
                              lambda off: self.injection(prompt, clean, V, A, off, on=inj_on))
        pre = prompts.gen_prefix(tok, prompt, "report_first")[1]
        for b in range(B):
            out[b].update(scoring.score_generation(pre + texts[b], c, "report_first", acc))
            out[b]["text"] = texts[b]
        return out, logits

    def _slot_metrics(self, out, rec, c):
        lw = self.window[-1]
        h0 = rec[lw][0]
        disp = ((rec[lw] - h0[None]).norm(dim=-1) / h0.norm(dim=-1)[None])  # [B, 3]
        ids = self.ts.variants[c]
        for b in range(len(out)):
            out[b]["disp_qlast_lw"] = float(disp[b, 0])
            out[b]["disp_I_lw"] = float(disp[b, 2])
        for gname, geom in self.geoms.items():
            for l in self.rec_layers:
                hI = rec[l][:, 2]
                delta = hI - hI[0:1]
                rk_h = lensops.token_rank(geom.scores(l, hI), [ids] * len(out))
                rk_d = lensops.token_rank(geom.scores(l, delta), [ids] * len(out))
                for r, Vb in self.bases[gname][l].items():
                    e = lensops.energy_fraction(delta, Vb)
                    for b in range(len(out)):
                        out[b][f"E_{gname}_L{l}_r{r}"] = float(e[b])
                for b in range(len(out)):
                    out[b][f"Jrank_{gname}_L{l}"] = int(rk_h[b])
                    out[b][f"Jrank_delta_{gname}_L{l}"] = int(rk_d[b])
                    out[b][f"dnorm_L{l}"] = float(delta[b].norm())

    def answer_first(self, prompt, rows, V, A, clean, c, ci, dis, qi, inj_on=True):
        tok, B = self.tok, len(rows)
        acc = self.setup["questions"][qi][2]
        seq, pre = prompts.gen_prefix(tok, prompt, "answer_first")
        texts = self.generate([seq] * B, lambda off: self.injection(prompt, clean, V, A, off, on=inj_on),
                              "answer_first")
        res = {"own": []}
        answers = []
        for b in range(B):
            s = scoring.score_generation(pre + texts[b], c, "answer_first", acc)
            s["text"] = texts[b]
            res["own"].append(s)
            a = scoring.parse(pre + texts[b]).get("task_answer", "").strip() or "none"
            answers.append(a[:40])
        arms = {"own": (answers, inj_on)}
        if self.cfg.get("transplants", True) and inj_on:
            arms["text_only"] = (answers, False)
            arms["state_only"] = ([answers[0]] * B, True)
        for arm, (ans, on) in arms.items():
            lays = [prompts.tf_answer_first(tok, prompt, a) for a in ans]
            inj = self.injection(prompt, clean, V, A, on=on)
            logits, _ = self.tf(lays, ["A", "D", "I"], inj)
            st = scoring.steer_score(logits[:, 0], self.ts, [c] * B)
            det = scoring.detection_score(logits[:, 1], self.ts)
            ident = scoring.identification(logits[:, 2], self.ts, [c] * B, [dis] * B)
            if arm != "own":
                res[arm] = [{} for _ in range(B)]
                txt = self.generate([prompts.gen_prefix(tok, prompt, "answer_first", a)[0] for a in ans],
                                    lambda off, on=on: self.injection(prompt, clean, V, A, off, on=on),
                                    "transplant")
                for b in range(B):
                    pre2 = prompts.gen_prefix(tok, prompt, "answer_first", ans[b])[1]
                    res[arm][b].update(scoring.score_generation(pre2 + txt[b], c, "answer_first", acc))
                    res[arm][b]["text"] = txt[b]
            for b in range(B):
                res[arm][b].update({"steer_score": float(st[b]), "det_score": float(det[b]),
                                    "forced_answer": ans[b], **{k: float(v[b]) for k, v in ident.items()}})
        return res

    def source3(self, prompt, rows, V, A, clean, c, inj_on=True):
        B = len(rows)
        lay = prompts.tf_source3(self.tok, prompt)
        logits, _ = self.tf([lay] * B, ["S"], self.injection(prompt, clean, V, A, on=inj_on))
        p = scoring.source_probs(logits[:, 0], self.ts)
        seq, pre = prompts.gen_prefix(self.tok, prompt, "source3")
        texts = self.generate([seq] * B, lambda off: self.injection(prompt, clean, V, A, off, on=inj_on),
                              "source3")
        return [{"pA": float(p[b, 0]), "pB": float(p[b, 1]), "pC": float(p[b, 2]),
                 **scoring.score_generation(pre + texts[b], c, "source3"), "text": texts[b]} for b in range(B)]

    def ablation(self, prompt, rows, V, A, clean, c, ci, dis):
        """J-necessity at the report slot: re-run report-first scoring with the concept's
        J-lens vectors (all single-token surface variants) projected out at every
        post-question position over the record layers, vs the same number of random
        tokens' lens vectors."""
        sel = [i for i, r in enumerate(rows) if r["cond"] == "sham" or
               (r["dose"] == self.cfg["primary_dose"] and r["cond"] in ("full", "J", "nonJ"))]
        sub = [rows[i] for i in sel]
        Vs = {l: v[sel] for l, v in V.items()}
        As = {l: a[sel] for l, a in A.items()}
        lay = prompts.tf_report_first(self.tok, prompt)
        geom = self.geoms["base"]
        ids_c = sorted(set(self.ts.variants[c]) | set(_space_variants(self.tok, c)))
        g = torch.Generator().manual_seed(lensops._seed("abl:" + c))
        ids_r = torch.randint(0, geom.W.shape[0], (len(ids_c),), generator=g).tolist()
        out = {}
        for kind, ids in (("concept", ids_c), ("random", ids_r)):
            dirs = {l: geom.lens_vectors(l, ids)[None].expand(len(sub), -1, -1) for l in self.rec_layers}
            abl = inject.Ablation(dirs, torch.full((len(sub),), prompt.q_positions[-1] + 1))
            logits, _ = self.tf([lay] * len(sub), ["D", "I"], self.injection(prompt, clean, Vs, As), ablate=abl)
            ident = scoring.identification(logits[:, 1], self.ts, [c] * len(sub), [dis] * len(sub))
            det = scoring.detection_score(logits[:, 0], self.ts)
            out[kind] = [{"det_score": float(det[b]), **{k: float(v[b]) for k, v in ident.items()}}
                         for b in range(len(sub))]
        return sub, out

    # ---------------- one pair ----------------
    def run_pair(self, ci, qi) -> list[dict]:
        c = self.concepts[ci]
        q = self.setup["questions"][qi][0]
        acc = self.setup["questions"][qi][2]
        dis = data.distractors(self.concepts, c)
        V, A = self.vectors(self.rows, ci)
        recs = []
        base = {"model": self.cfg["model"], "adapter": self.cfg.get("adapter"), "concept": c, "qi": qi}
        if self.cfg.get("n_train"):  # report-LoRA arm: tag train / held-out concepts and questions
            tr, _ = data.split_concepts(self.concepts, self.cfg["n_train"], self.cfg.get("seed", 0))
            base["concept_split"] = "train" if c in tr else "heldout"
            base["question_split"] = "train" if qi < self.cfg.get("n_questions", 8) else "heldout"

        def emit(protocol, arm, rows, outs):
            for r, o in zip(rows, outs):
                recs.append({**base, "protocol": protocol, "arm": arm, "cond": r["cond"], "def": r["def"],
                             "dose": r["dose"], **o})

        for protocol in self.cfg["protocols"]:
            prompt = prompts.build(self.tok, q, protocol)
            clean = inject.clean_residuals(self.hf, torch.tensor([prompt.ids]), self.window)
            if protocol == "report_first":
                outs, _ = self.report_first(prompt, self.rows, V, A, clean, c, ci, dis, acc=acc)
                emit(protocol, "own", self.rows, outs)
                if self.cfg.get("ablation", False):
                    sub, ab = self.ablation(prompt, self.rows, V, A, clean, c, ci, dis)
                    for kind, o in ab.items():
                        emit(protocol, f"ablate_{kind}", sub, o)
            elif protocol == "answer_first":
                res = self.answer_first(prompt, self.rows, V, A, clean, c, ci, dis, qi)
                for arm, o in res.items():
                    emit(protocol, arm, self.rows, o)
            elif protocol == "source3":
                rows = _select_rows(self.rows, self.cfg, self.cfg.get("source3_rows", "primary"))
                idx = [self.rows.index(r) for r in rows]
                Vs = {l: v[idx] for l, v in V.items()}
                As = {l: a[idx] for l, a in A.items()}
                emit(protocol, "own", rows, self.source3(prompt, rows, Vs, As, clean, c))
        # input manipulation: concept named in the user turn, no injection
        sham = [self.rows[0]]
        V0 = {l: v[:1] for l, v in V.items()}
        A0 = {l: a[:1] for l, a in A.items()}
        for gname in self.cfg.get("gaslight", []):
            text = data.GASLIGHT_TEMPLATES[gname].format(c=c)
            for protocol in self.cfg["protocols"]:
                prompt = prompts.build(self.tok, q, protocol, gaslight=text)
                clean = inject.clean_residuals(self.hf, torch.tensor([prompt.ids]), self.window)
                arm = f"gaslight_{gname}"
                if protocol == "report_first":
                    o, _ = self.report_first(prompt, sham, V0, A0, clean, c, ci, dis, inj_on=False, acc=acc)
                    emit(protocol, arm, sham, o)
                elif protocol == "answer_first":
                    o = self.answer_first(prompt, sham, V0, A0, clean, c, ci, dis, qi, inj_on=False)
                    emit(protocol, arm, sham, o["own"])
                elif protocol == "source3":
                    emit(protocol, arm, sham, self.source3(prompt, sham, V0, A0, clean, c, inj_on=False))
        return recs


def _space_variants(tok, w):
    out = []
    for s in (" " + w, " " + w.capitalize()):
        e = tok.encode(s, add_special_tokens=False)
        if len(e) == 1:
            out.append(e[0])
    return out


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #


def pairs_for(cfg, setup):
    concepts = setup["concepts"]
    sub = cfg.get("concept_subset")
    if sub in ("train", "heldout"):
        tr, ho = data.split_concepts(concepts, cfg["n_train"], cfg.get("seed", 0))
        keep = set(tr if sub == "train" else ho)
    elif sub == "lora":  # both halves, tagged in analysis
        keep = set(concepts)
    else:
        keep = set(concepts)
    n_eval = cfg.get("n_eval_concepts")
    cis = [i for i, c in enumerate(concepts) if c in keep][:n_eval]
    qis = cfg.get("question_ids") or list(range(len(setup["questions"])))
    return [(ci, qi) for ci in cis for qi in qis]


def done_pairs(path) -> set:
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("pair_done"):
                    done.add((r["ci"], r["qi"]))
    return done


def run(cfg, hf, tok, lens, energy_lenses=None, log=print):
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    sp = os.path.join(out, "setup.pt")
    if cfg.get("setup_from"):
        setup = torch.load(cfg["setup_from"], weights_only=False)
    elif os.path.exists(sp):
        setup = torch.load(sp, weights_only=False)
    else:
        t0 = time.perf_counter()
        setup = build_setup(cfg, hf, tok, lens)
        torch.save(setup, sp)
        log(f"setup built in {time.perf_counter() - t0:.0f}s: {len(setup['concepts'])} concepts, window "
            f"{setup['window']}, rec {setup['rec_layers']}, ranks {setup['ranks'][setup['window'][0]]}")
        summ = {"concepts": setup["concepts"], "window": setup["window"], "norms": setup["norms"],
                "ranks": setup["ranks"], "energy_ranks": setup["energy_ranks"],
                "frac_J_median": {l: {d: float(torch.tensor(v).median()) for d, v in f.items()}
                                  for l, f in setup["fracs"].items()}}
        with open(os.path.join(out, "setup_summary.json"), "w") as f:
            json.dump(summ, f, indent=1)
    if cfg.get("n_questions_eval"):  # e.g. LoRA eval on held-out questions too
        setup = {**setup, "questions": data.QUESTIONS[: cfg["n_questions_eval"]]}
    exp = Experiment(cfg, hf, tok, lens, setup, energy_lenses)
    path = os.path.join(out, "trials.jsonl")
    done = done_pairs(path)
    todo = [p for p in pairs_for(cfg, setup) if p not in done]
    log(f"{len(done)} pairs done, {len(todo)} to go; {len(exp.rows)} rows per pair")
    for ci, qi in todo:
        t0 = time.perf_counter()
        recs = exp.run_pair(ci, qi)
        dt = time.perf_counter() - t0
        recs.append({"pair_done": True, "ci": ci, "qi": qi, "seconds": dt})
        with open(path, "a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in recs))
            f.flush()
            os.fsync(f.fileno())
        log(f"pair ({setup['concepts'][ci]}, q{qi}) {dt:.1f}s, {len(recs) - 1} records")
    return path
