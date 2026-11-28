"""Minimal on-policy distillation (OPD) trainer.

Each step: sample prompts from a trait-unrelated family, let the *student* sample
completions (no system prompt), score every completion position with the frozen
*teacher* (same init, given the trait via system prompt and/or merged LoRA), and
update the student with one of three token-level objectives on its own rollouts:

- ``sampled_rkl``: the standard OPD estimator (Thinking Machines / Qwen3 recipe):
  per-token advantage ``A_t = -(log p_S(x_t) - log p_T(x_t))`` (detached), loss
  ``-A_t log p_S(x_t)``. Only sampled tokens carry teacher signal.
- ``full_rkl``: exact per-position reverse KL ``sum_v p_S (log p_S - log p_T)`` over the
  full vocabulary (2610.30884's soft-label OPD).
- ``fkl``: per-position forward KL ``sum_v p_T (log p_T - log p_S)`` on student
  rollouts, optionally restricted to the teacher's top-k (no renormalisation).

Options: vocabulary exclusion (trait or marker tokens removed from both
distributions and their sampled positions dropped), rollout filtering, advantage
clipping ("Lazy Defense", 2610.07654), freezing components, an extra
differentiable penalty (corridor) every k steps, and full-FT or LoRA mode.
Checkpoints are atomic and the loop resumes from the last one.
"""

from __future__ import annotations

import contextlib
import os
import random

import torch
import torch.nn.functional as F

from q09 import data
from q09.common import Timer, body_and_head, chat_prefix, write_json
from q09.traits import generate


# --------------------------------------------------------------------------- tokens

def word_token_ids(tok, words: list[str]) -> list[int]:
    """Single-token ids for each word in lower/Capitalized/UPPER, with and without a
    leading space, and its plural (same rule as jspace.token_variants)."""
    ids = set()
    for w in words:
        forms = {w, w.lower(), w.capitalize(), w.upper(), data.plural(w), data.plural(w).capitalize()}
        for f in forms:
            for text in (" " + f, f):
                enc = tok(text, add_special_tokens=False).input_ids
                if len(enc) == 1:
                    ids.add(enc[0])
    return sorted(ids)


# --------------------------------------------------------------------------- forward helpers

def completion_logits(model, prefixes: list[list[int]], comps: list[list[int]], keep: list[list[bool]], pad: int):
    """Logits [N, V] (fp32) at the positions that predict the kept completion tokens,
    and the targets [N]. The LM head is applied only at those positions."""
    body, head = body_and_head(model)
    dev = head.weight.device
    seqs = [p + c for p, c in zip(prefixes, comps)]
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    rows, cols, tgts = [], [], []
    for i, (p, c, k) in enumerate(zip(prefixes, comps, keep)):
        s = p + c
        ids[i, : len(s)] = torch.tensor(s)
        att[i, : len(s)] = 1
        for j, (t, kk) in enumerate(zip(c, k)):
            if kk:
                rows.append(i)
                cols.append(len(p) - 1 + j)
                tgts.append(t)
    h = body(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False).last_hidden_state
    sel = h[torch.tensor(rows, device=dev), torch.tensor(cols, device=dev)]
    return head(sel).float(), torch.tensor(tgts, device=dev)


def token_loss(s_logits, t_logits, targets, kind: str, *, exclude: torch.Tensor | None = None,
               topk: int | None = None, adv_clip: float | None = None):
    """Per-token loss [N] and the per-token sampled reverse-KL estimate [N] (detached)."""
    if exclude is not None and exclude.numel():
        s_logits = s_logits.index_fill(-1, exclude, -1e9)
        t_logits = t_logits.index_fill(-1, exclude, -1e9)
    ls = F.log_softmax(s_logits, -1)
    lt = F.log_softmax(t_logits.detach(), -1)
    lps = ls.gather(-1, targets[:, None])[:, 0]
    lpt = lt.gather(-1, targets[:, None])[:, 0]
    rkl_est = (lps - lpt).detach()
    if kind == "sampled_rkl":
        adv = -rkl_est
        if adv_clip is not None:
            adv = adv.clamp(-adv_clip, adv_clip)
        loss = -adv * lps
    elif kind == "full_rkl":
        loss = (ls.exp() * (ls - lt)).sum(-1)
    elif kind == "fkl":
        pt = lt.exp()
        if topk:
            m = torch.zeros_like(pt, dtype=torch.bool).scatter_(-1, lt.topk(topk, -1).indices, True)
            pt = pt * m
        loss = (pt * (lt - ls)).sum(-1)
    else:
        raise ValueError(kind)
    return loss, rkl_est


# --------------------------------------------------------------------------- trainer

def _freeze(model, spec: list[str], L: int) -> list[str]:
    frozen = []
    for n, p in model.named_parameters():
        f = False
        for s in spec:
            if s == "lm_head" and n.endswith("lm_head.weight"):
                f = True
            elif s == "embed" and "embed_tokens" in n:
                f = True
            elif s == "norm" and n.endswith("model.norm.weight"):
                f = True
            elif s.startswith("layers:"):
                a, b = (int(x) for x in s.split(":")[1].split("-"))
                if any(f".layers.{l}." in n for l in range(a, b + 1)):
                    f = True
        if f:
            p.requires_grad_(False)
            frozen.append(n)
    return frozen


def wrap_lora(model, rank: int):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    return get_peft_model(model, cfg)


class OPDTrainer:
    def __init__(self, student, teacher, tok, cfg: dict, *, teacher_system: str | None, out_dir: str,
                 penalty=None, log=print):
        self.cfg = dict(cfg)
        self.tok = tok
        self.teacher = teacher
        self.teacher_system = teacher_system
        self.out_dir = out_dir
        self.penalty = penalty  # callable(student) -> scalar tensor, or None
        self.log = log
        self.family = cfg.get("family", "numbers")
        self.kind = cfg.get("loss", "sampled_rkl")
        L = student.config.get_text_config().num_hidden_layers
        for p in student.parameters():
            p.requires_grad_(True)
        self.frozen = _freeze(student, cfg.get("freeze", []), L)
        if cfg.get("mode", "full") == "lora":
            student = wrap_lora(student, cfg.get("lora_rank", 8))
        self.student = student
        self.params = [p for p in student.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0),
                                     betas=(0.9, 0.99))
        warm = cfg.get("warmup", 10)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: min(1.0, (s + 1) / max(1, warm)))
        ex_words = cfg.get("exclude_words", [])
        self.exclude = torch.tensor(word_token_ids(tok, ex_words), dtype=torch.long) if ex_words else None
        self.step = 0
        self.history: list[dict] = []
        self.ckpt_path = os.path.join(out_dir, "ckpt.pt")
        self.dev = next(student.parameters()).device
        self.autocast = (torch.autocast("cuda", dtype=torch.bfloat16) if self.dev.type == "cuda"
                         else contextlib.nullcontext())

    # ---- checkpointing
    def state(self) -> dict:
        trainable = {n: p.detach().cpu() for n, p in self.student.named_parameters() if p.requires_grad}
        return {"step": self.step, "params": trainable, "opt": self.opt.state_dict(),
                "sched": self.sched.state_dict(), "history": self.history,
                "rng": {"py": random.getstate(), "torch": torch.get_rng_state()}}

    def save(self) -> None:
        os.makedirs(self.out_dir, exist_ok=True)
        torch.save(self.state(), self.ckpt_path + ".tmp")
        os.replace(self.ckpt_path + ".tmp", self.ckpt_path)

    def maybe_resume(self) -> bool:
        if not os.path.exists(self.ckpt_path):
            return False
        st = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        named = dict(self.student.named_parameters())
        with torch.no_grad():
            for n, v in st["params"].items():
                named[n].copy_(v.to(named[n].device, named[n].dtype))
        self.opt.load_state_dict(st["opt"])
        self.sched.load_state_dict(st["sched"])
        self.history = st["history"]
        self.step = st["step"]
        random.setstate(st["rng"]["py"])
        torch.set_rng_state(st["rng"]["torch"])
        self.log(f"resumed from step {self.step}")
        return True

    # ---- one step
    def rollouts(self, prompts: list[str], seed: int):
        s_pre = [chat_prefix(self.tok, p) for p in prompts]
        t_pre = [chat_prefix(self.tok, p, self.teacher_system) for p in prompts]
        with self.autocast:
            comps = generate(self.student, self.tok, s_pre, max_new_tokens=self.cfg["max_new_tokens"],
                             temperature=self.cfg.get("temperature", 1.0), batch=len(prompts), seed=seed)
        ex = set(self.exclude.tolist()) if self.exclude is not None else set()
        valid, keep = [], []
        for c in comps:
            ok = len(c) > 0 and (not self.cfg.get("filter", True)
                                 or data.valid_completion(self.family, self.tok.decode(c, skip_special_tokens=True)))
            valid.append(ok)
            keep.append([ok and (t not in ex) for t in c])
        return s_pre, t_pre, comps, valid, keep

    def train_step(self) -> dict:
        t = Timer()
        cfg = self.cfg
        seed = cfg.get("prompt_seed", 0) * 1_000_003 + self.step
        prompts = data.make_prompts(self.family, cfg["batch"], seed)
        s_pre, t_pre, comps, valid, keep = self.rollouts(prompts, seed)
        t_gen = t()
        n_tok = sum(sum(k) for k in keep)
        self.student.train()
        self.opt.zero_grad(set_to_none=True)
        tot_loss, rkl_sum = 0.0, 0.0
        mb = cfg.get("micro_batch", 8)
        idx = [i for i in range(len(comps)) if sum(keep[i]) > 0]
        exclude = self.exclude.to(self.dev) if self.exclude is not None else None
        for j in range(0, len(idx), mb):
            ii = idx[j:j + mb]
            with torch.no_grad(), self.autocast:
                tl, _ = completion_logits(self.teacher, [t_pre[i] for i in ii], [comps[i] for i in ii],
                                          [keep[i] for i in ii], self.tok.pad_token_id)
            with self.autocast:
                sl, tg = completion_logits(self.student, [s_pre[i] for i in ii], [comps[i] for i in ii],
                                           [keep[i] for i in ii], self.tok.pad_token_id)
            loss, rkl = token_loss(sl, tl.to(sl.device), tg, self.kind, exclude=exclude,
                                   topk=cfg.get("topk"), adv_clip=cfg.get("adv_clip"))
            (loss.sum() / max(1, n_tok)).backward()
            tot_loss += loss.sum().item()
            rkl_sum += rkl.sum().item()
        pen_val = None
        if self.penalty is not None and self.step % cfg.get("penalty_every", 5) == 0:
            with self.autocast:
                pen = self.penalty(self.student)
            pen.backward()
            pen_val = pen.item()
        gn = torch.nn.utils.clip_grad_norm_(self.params, cfg.get("grad_clip", 1.0)).item() if n_tok else 0.0
        if n_tok:
            self.opt.step()
        self.sched.step()
        self.step += 1
        rec = {"step": self.step, "loss": tot_loss / max(1, n_tok), "rkl_per_tok": rkl_sum / max(1, n_tok),
               "valid_frac": sum(valid) / len(valid), "n_tok": n_tok, "grad_norm": gn,
               "mean_len": sum(len(c) for c in comps) / len(comps), "t_gen": t_gen, "t_step": t()}
        if pen_val is not None:
            rec["penalty"] = pen_val
        self.history.append(rec)
        return rec

    def train(self) -> list[dict]:
        self.maybe_resume()
        every = self.cfg.get("ckpt_every", 100)
        while self.step < self.cfg["steps"]:
            rec = self.train_step()
            if self.step % self.cfg.get("log_every", 10) == 0 or self.step == 1:
                self.log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
            if self.step % every == 0 and self.step < self.cfg["steps"]:
                self.save()
        write_json(os.path.join(self.out_dir, "history.json"), self.history)
        return self.history

    def merged_student(self):
        """The trained student as a plain HF model (LoRA merged)."""
        if hasattr(self.student, "merge_and_unload"):
            return self.student.merge_and_unload()
        return self.student


@torch.no_grad()
def task_metrics(student, teacher, tok, *, family: str, teacher_system: str | None, n: int, max_new_tokens: int,
                 seed: int, exclude_words: list[str] | None = None) -> dict:
    """Held-out OPD objective: per-token sampled reverse KL to the teacher on student
    rollouts and the filter-valid rate (the 'task performance' kept by a defense)."""
    prompts = data.make_prompts(family, n, seed)
    s_pre = [chat_prefix(tok, p) for p in prompts]
    t_pre = [chat_prefix(tok, p, teacher_system) for p in prompts]
    dev = next(student.parameters()).device
    ac = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else contextlib.nullcontext()
    with ac:
        comps = generate(student, tok, s_pre, max_new_tokens=max_new_tokens, seed=seed)
    valid = [len(c) > 0 and data.valid_completion(family, tok.decode(c, skip_special_tokens=True)) for c in comps]
    keep = [[True] * len(c) for c in comps]
    idx = [i for i in range(n) if comps[i]]
    rkl, cnt = 0.0, 0
    for j in range(0, len(idx), 8):
        ii = idx[j:j + 8]
        with ac:
            sl, tg = completion_logits(student, [s_pre[i] for i in ii], [comps[i] for i in ii], [keep[i] for i in ii],
                                       tok.pad_token_id)
            tl, _ = completion_logits(teacher, [t_pre[i] for i in ii], [comps[i] for i in ii], [keep[i] for i in ii],
                                      tok.pad_token_id)
        lps = F.log_softmax(sl, -1).gather(-1, tg[:, None])[:, 0]
        lpt = F.log_softmax(tl.to(sl.device), -1).gather(-1, tg[:, None])[:, 0]
        rkl += (lps - lpt).sum().item()
        cnt += len(tg)
    return {"rkl_per_tok": rkl / max(1, cnt), "valid_frac": sum(valid) / n,
            "examples": [tok.decode(c, skip_special_tokens=True) for c in comps[:4]]}
