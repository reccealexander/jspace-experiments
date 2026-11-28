"""Minimal, resumable LoRA SFT trainer for HF causal LMs (Qwen3 layout).

Generic on purpose (Q03/Q04 can reuse it):

* examples are ``{"input_ids": [...], "labels": [...], **extra}`` with ``-100``
  on positions that carry no loss; ``labels[t]`` is the target *for* token
  ``t`` (that is, already shifted: the logit at position ``t-1`` predicts it);
* only LoRA parameters train (see :mod:`q12.lora`);
* an optional ``extra_loss`` callable adds a differentiable penalty computed
  from residual-stream activations at ``extra_loss.layers`` (used here for the
  adaptive attack against the lens detector);
* checkpoints (adapter + optimizer + RNG + step) are written atomically every
  ``ckpt_every`` steps, and a rerun resumes from the last one.

Logits are computed only at labelled positions, so the [B, T, vocab] tensor is
never materialized.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from q12.lora import lora_parameters, load_lora, save_lora


@dataclass
class SFTConfig:
    lr: float = 2e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.0
    warmup_steps: int = 10
    max_steps: int = 100
    micro_batch: int = 4
    grad_accum: int = 4
    max_grad_norm: float = 1.0
    seed: int = 0
    ckpt_every: int = 50
    log_every: int = 10
    grad_checkpointing: bool = False


def lr_at(step: int, cfg: SFTConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    frac = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    frac = min(1.0, frac)
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * frac)))


def collate(examples: list[dict], pad_id: int, device) -> dict:
    T = max(len(e["input_ids"]) for e in examples)
    B = len(examples)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    labels = torch.full((B, T), -100, dtype=torch.long)
    mask = torch.zeros((B, T), dtype=torch.long)
    for i, e in enumerate(examples):
        n = len(e["input_ids"])
        ids[i, :n] = torch.tensor(e["input_ids"])
        labels[i, :n] = torch.tensor(e["labels"])
        mask[i, :n] = 1
    return {"input_ids": ids.to(device), "labels": labels.to(device),
            "attention_mask": mask.to(device), "examples": examples}


def decoder_and_head(model):
    return model.model, model.lm_head


def decoder_layers(model):
    return model.model.layers


def forward_with_acts(model, batch: dict, layers=()):
    """Run the decoder, capturing block outputs at ``layers`` (with grad).
    Returns (final hidden after norm [B,T,d], {layer: [B,T,d]})."""
    acts: dict[int, torch.Tensor] = {}
    handles = []
    blocks = decoder_layers(model)
    for l in layers:
        def hook(mod, inp, out, _l=l):
            acts[_l] = out if torch.is_tensor(out) else out[0]
        handles.append(blocks[l].register_forward_hook(hook))
    try:
        dec, _ = decoder_and_head(model)
        out = dec(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return out.last_hidden_state, acts


def ce_loss(model, hidden: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Cross-entropy at labelled positions. labels[t] is predicted from position t-1."""
    tgt = labels[:, 1:]
    sel = tgt != -100
    n = int(sel.sum())
    if n == 0:
        return hidden.sum() * 0.0, 0
    h = hidden[:, :-1][sel]
    _, head = decoder_and_head(model)
    logits = head(h).float()
    return F.cross_entropy(logits, tgt[sel]), n


def _atomic_torch_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rng_state():
    st = {"torch": torch.get_rng_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st):
    torch.set_rng_state(st["torch"])
    random.setstate(st["python"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def batch_order(n: int, seed: int, epoch: int) -> list[int]:
    idx = list(range(n))
    random.Random(seed * 100003 + epoch).shuffle(idx)
    return idx


def train_sft(model, examples: list[dict], cfg: SFTConfig, out_dir: str, *, pad_id: int,
              extra_loss=None, device=None, log=print) -> dict:
    """Train the LoRA parameters already injected into ``model``. Idempotent:
    returns immediately if ``out_dir/DONE`` exists; resumes from
    ``out_dir/ckpt.pt`` if present."""
    os.makedirs(out_dir, exist_ok=True)
    final_path = os.path.join(out_dir, "adapter.safetensors")
    done_path = os.path.join(out_dir, "DONE")
    if os.path.exists(done_path):
        load_lora(model, final_path)
        return json.load(open(os.path.join(out_dir, "train_summary.json")))
    device = device or next(model.parameters()).device
    params = lora_parameters(model)
    if not params:
        raise ValueError("inject_lora first")
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.999))
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    step, cursor, epoch = 0, 0, 0
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    if os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        with torch.no_grad():
            for p, v in zip(params, st["params"]):
                p.copy_(v.to(p.device))
        opt.load_state_dict(st["opt"])
        step, cursor, epoch = st["step"], st["cursor"], st["epoch"]
        _set_rng_state(st["rng"])
        log(f"[sft] resumed from step {step}")
    if cfg.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    order = batch_order(len(examples), cfg.seed, epoch)
    layers = tuple(getattr(extra_loss, "layers", ()) or ())
    log_f = open(os.path.join(out_dir, "train_log.jsonl"), "a")
    t0 = time.time()
    n_tokens = 0

    def save_ckpt():
        _atomic_torch_save({"params": [p.detach().cpu() for p in params], "opt": opt.state_dict(),
                            "step": step, "cursor": cursor, "epoch": epoch, "rng": _rng_state(),
                            "cfg": asdict(cfg)}, ckpt_path)

    while step < cfg.max_steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        opt.zero_grad(set_to_none=True)
        stats = {"ce": 0.0, "extra": 0.0}
        for _ in range(cfg.grad_accum):
            if cursor + cfg.micro_batch > len(order):
                epoch += 1
                cursor = 0
                order = batch_order(len(examples), cfg.seed, epoch)
            mb = [examples[i] for i in order[cursor: cursor + cfg.micro_batch]]
            cursor += cfg.micro_batch
            batch = collate(mb, pad_id, device)
            hidden, acts = forward_with_acts(model, batch, layers)
            ce, n = ce_loss(model, hidden, batch["labels"])
            loss = ce
            stats["ce"] += ce.item() / cfg.grad_accum
            if extra_loss is not None:
                ex = extra_loss(model, batch, acts)
                loss = loss + ex
                stats["extra"] += float(ex.detach()) / cfg.grad_accum
            (loss / cfg.grad_accum).backward()
            n_tokens += int(batch["attention_mask"].sum())
        gnorm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
        opt.step()
        step += 1
        if step % cfg.log_every == 0 or step == cfg.max_steps:
            rec = {"step": step, "lr": lr_at(step - 1, cfg), "grad_norm": float(gnorm),
                   "elapsed_s": time.time() - t0, "tokens": n_tokens, **stats}
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            log(f"[sft] {rec}")
        if step % cfg.ckpt_every == 0 and step < cfg.max_steps:
            save_ckpt()
    model.eval()
    if cfg.grad_checkpointing:
        model.gradient_checkpointing_disable()
    save_lora(model, final_path)
    summary = {"steps": step, "elapsed_s": time.time() - t0, "tokens_this_run": n_tokens,
               "n_examples": len(examples), "cfg": asdict(cfg)}
    json.dump(summary, open(os.path.join(out_dir, "train_summary.json"), "w"), indent=1)
    open(done_path, "w").write("ok\n")
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    log_f.close()
    return summary
