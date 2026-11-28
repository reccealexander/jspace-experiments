"""LoRA SFT on the two-hop family with log-spaced checkpoints; resumable.

The loop is generic over a ``batch_fn(step) -> list[(ids, n_prompt)]``: loss is
next-token cross-entropy on the completion tokens only. ``train_task`` wires it
to the Q04 task family; other projects can call ``sft`` directly.

Learning rate is constant after a linear warmup, so every step is the same
"dose" of practice (a decaying schedule would make late practice cheaper).
Batches are a pure function of (seed, step), so resuming needs only the adapter,
the optimizer state and the step counter.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable

import torch

from q04 import lora as L
from q04.tasks import TaskFamily, training_example


def log2_steps(max_steps: int, first: int = 8, include_zero: bool = True) -> list[int]:
    """0, first, 2*first, ..., up to max_steps (max_steps always included)."""
    out = [0] if include_zero else []
    s = first
    while s < max_steps:
        out.append(s)
        s *= 2
    out.append(max_steps)
    return sorted(set(out))


def collate(examples, pad_id: int, device):
    T = max(len(ids) for ids, _ in examples)
    ids = torch.full((len(examples), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(examples), T), dtype=torch.long)
    # (batch, position) of each predicting position and the token it predicts
    rows, cols, tgts = [], [], []
    for b, (seq, n_prompt) in enumerate(examples):
        ids[b, : len(seq)] = torch.tensor(seq)
        mask[b, : len(seq)] = 1
        for p in range(n_prompt - 1, len(seq) - 1):
            rows.append(b)
            cols.append(p)
            tgts.append(seq[p + 1])
    first = [i for i, (b, p) in enumerate(zip(rows, cols)) if p == examples[b][1] - 1]
    return (ids.to(device), mask.to(device), torch.tensor(rows, device=device),
            torch.tensor(cols, device=device), torch.tensor(tgts, device=device), first)


def completion_loss(hf_model, batch):
    """Mean CE over completion tokens, plus first-answer-token accuracy."""
    ids, mask, rows, cols, tgts, first = batch
    h = hf_model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    logits = hf_model.lm_head(h[rows, cols]).float()
    loss = torch.nn.functional.cross_entropy(logits, tgts)
    with torch.no_grad():
        acc = (logits[first].argmax(-1) == tgts[first]).float().mean().item()
    return loss, acc


def _atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def sft(hf_model, batch_fn: Callable[[int], list], *, out_dir: str, max_steps: int, ckpt_steps,
        lr: float = 1e-4, warmup: int = 20, weight_decay: float = 0.0, grad_clip: float = 1.0,
        resume_every: int = 200, log_every: int = 10, pad_id: int = 0, meta_fn=None, device=None):
    """Train the LoRA parameters already injected into ``hf_model``.

    Writes ``out_dir/ckpt/step_XXXXXX.pt`` (adapter + meta) at every step in
    ``ckpt_steps`` (step 0 is the untrained adapter), ``out_dir/resume.pt``,
    ``out_dir/train_log.jsonl`` and ``out_dir/TRAIN_DONE``. Re-running resumes."""
    device = device or next(hf_model.parameters()).device
    ckpt_dir = os.path.join(out_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    done_path = os.path.join(out_dir, "TRAIN_DONE")
    if os.path.exists(done_path):
        return
    ckpt_steps = sorted(set(ckpt_steps))
    params = L.lora_parameters(hf_model)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999))
    resume_path = os.path.join(out_dir, "resume.pt")
    step = 0
    if os.path.exists(resume_path):
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        L.load_lora_state_dict(hf_model, st["lora"])
        opt.load_state_dict(st["opt"])
        step = st["step"]
        print(f"[sft] resumed at step {step}", flush=True)

    def save_resume():
        L._atomic_save({"lora": L.lora_state_dict(hf_model), "opt": opt.state_dict(), "step": step}, resume_path)

    def ckpt(s):
        path = os.path.join(ckpt_dir, f"step_{s:06d}.pt")
        if not os.path.exists(path):
            L.save_adapter(path, hf_model, meta=dict(step=s, lora_delta_fro=L.delta_norm(hf_model),
                                                     **(meta_fn(s) if meta_fn else {})))

    if step == 0 and 0 in ckpt_steps:
        ckpt(0)
    hf_model.train()
    log = open(os.path.join(out_dir, "train_log.jsonl"), "a")
    t0, run_loss, run_acc, n_run = time.perf_counter(), 0.0, 0.0, 0
    while step < max_steps:
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (step + 1) / max(1, warmup))
        batch = collate(batch_fn(step), pad_id, device)
        loss, acc = completion_loss(hf_model, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, grad_clip).item()
        opt.step()
        step += 1
        run_loss, run_acc, n_run = run_loss + loss.item(), run_acc + acc, n_run + 1
        if step % log_every == 0 or step == max_steps or step in ckpt_steps:
            rec = {"step": step, "loss": run_loss / n_run, "acc_first": run_acc / n_run, "grad_norm": gnorm,
                   "lr": opt.param_groups[0]["lr"], "s_per_step": (time.perf_counter() - t0) / n_run}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"[sft] {json.dumps(rec)}", flush=True)
            t0, run_loss, run_acc, n_run = time.perf_counter(), 0.0, 0.0, 0
        if step in ckpt_steps:
            ckpt(step)
        if step % resume_every == 0 or step in ckpt_steps:
            save_resume()
    save_resume()
    log.close()
    hf_model.eval()
    _atomic_json({"max_steps": max_steps, "ckpt_steps": ckpt_steps}, done_path)


def train_task(cfg: dict, hf_model, tok, out_dir: str):
    """Q04 wiring: inject LoRA, build the arm's sampler, run :func:`sft`."""
    t = cfg["train"]
    fam = TaskFamily(tok, task_seed=cfg["task"]["task_seed"], n_heldout=cfg["task"]["n_heldout"])
    arm, seed = cfg["arm"], cfg["seed"]
    torch.manual_seed(seed)
    if not L.lora_modules(hf_model):
        lc = cfg["lora"]
        L.inject_lora(hf_model, r=lc["r"], alpha=lc["alpha"], dropout=lc.get("dropout", 0.0),
                      targets=tuple(lc.get("targets", L.DEFAULT_TARGETS)), seed=seed)
    bs = t["batch_size"]
    p_cap = fam.p_capital(arm)

    def batch_fn(step):
        return [training_example(tok, it) for it in fam.sample_batch(arm, step, bs, seed)]

    def meta_fn(step):
        return {"arm": arm, "seed": seed, "capital_dose": step * bs * p_cap, "examples": step * bs}

    ckpt_steps = t.get("ckpt_steps") or log2_steps(t["max_steps"], first=t.get("first_ckpt", 8))
    os.makedirs(out_dir, exist_ok=True)
    _atomic_json({"task": fam.summary(), "n_lora_params": L.n_lora_params(hf_model), "cfg": cfg},
                 os.path.join(out_dir, "train_meta.json"))
    sft(hf_model, batch_fn, out_dir=out_dir, max_steps=t["max_steps"], ckpt_steps=ckpt_steps, lr=t["lr"],
        warmup=t.get("warmup", 20), weight_decay=t.get("weight_decay", 0.0), grad_clip=t.get("grad_clip", 1.0),
        resume_every=t.get("resume_every", 200), log_every=t.get("log_every", 10),
        pad_id=tok.pad_token_id if tok.pad_token_id is not None else 0, meta_fn=meta_fn)
    return ckpt_steps
