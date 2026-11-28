"""A minimal, self-contained GRPO trainer for LoRA policies (no trl).

Usage::

    model = make_lora_model(hf_model, LoraSpec(r=16), seed=0)
    trainer = GRPOTrainer(model, tok, task, GRPOConfig(...), out_dir)
    trainer.train()          # resumable; checkpoints under out_dir/ckpt/step_XXXXX

A ``task`` supplies prompts and rewards (see :class:`Task`). Rewards may depend
on the policy's own residuals: the trainer runs a no-grad *scoring pass* over the
sampled sequences with residual capture at ``task.capture_layers`` and hands the
captured tensors to ``task.monitor_scores``. A task may also define
``grad_penalty`` (a differentiable function of the training-pass residuals) for
white-box pressure; it is added to the loss with weight ``task.grad_penalty_coef``.

One step: sample ``prompts_per_step`` prompts x ``group_size`` completions ->
scoring pass (monitor scores, old/ref log-probs) -> rewards -> group-normalized
advantages -> ``ppo_epochs`` passes of the clipped surrogate in micro-batches ->
AdamW step on the LoRA parameters.
"""

from __future__ import annotations

import glob
import json
import os
import random
import shutil
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import torch

from q03.rl.grpo import group_advantages, policy_loss, token_logprobs
from q03.rl.hooks import capture_residuals
from q03.rl.rollout import Batch, eos_ids, generate, pack


@dataclass
class LoraSpec:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.0
    targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass
class GRPOConfig:
    steps: int = 200
    prompts_per_step: int = 8
    group_size: int = 8
    lr: float = 5e-5
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.99)
    grad_clip: float = 1.0
    max_new_tokens: int = 80
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    gen_batch: int = 64
    micro_batch: int = 16
    ppo_epochs: int = 1
    clip_eps: float = 0.2
    kl_coef: float = 0.0
    scale_adv_by_std: bool = True
    loss_agg: str = "token"
    save_every: int = 50
    keep_steps: list[int] = field(default_factory=list)  # adapters kept for analysis (others pruned)
    seed: int = 0
    grad_checkpointing: bool = False


class Task(Protocol):
    capture_layers: list[int]
    grad_penalty_coef: float

    def sample(self, rng: random.Random, n: int) -> list[Any]: ...
    def prompt(self, item) -> str: ...
    def monitor_scores(self, items, batch: Batch, captured: dict) -> dict[str, torch.Tensor]: ...
    def rewards(self, items, texts: list[str], batch: Batch, scores: dict[str, torch.Tensor]): ...
    def grad_penalty(self, items, batch: Batch, captured: dict) -> torch.Tensor | None: ...


def make_lora_model(hf_model, spec: LoraSpec, *, seed: int = 0):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    cfg = LoraConfig(r=spec.r, lora_alpha=spec.alpha, lora_dropout=spec.dropout,
                     target_modules=list(spec.targets), bias="none", task_type="CAUSAL_LM")
    return get_peft_model(hf_model, cfg)


def _write_json(path, obj):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


class GRPOTrainer:
    def __init__(self, model, tok, task: Task, cfg: GRPOConfig, out_dir: str, *, log=print):
        self.model, self.tok, self.task, self.cfg = model, tok, task, cfg
        self.out_dir = out_dir
        self.ckpt_dir = os.path.join(out_dir, "ckpt")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.log = log
        self.device = next(model.parameters()).device
        self.params = [p for p in model.parameters() if p.requires_grad]
        if not self.params:
            raise ValueError("model has no trainable parameters (wrap with make_lora_model first)")
        self.opt = torch.optim.AdamW(self.params, lr=cfg.lr, betas=tuple(cfg.betas), weight_decay=cfg.weight_decay)
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_ids(model, tok)[0]
        self.step_idx = 0
        self.has_adapter = hasattr(model, "disable_adapter")
        if cfg.grad_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

    # ------------------------------------------------------------ checkpoint
    def _step_dir(self, step):
        return os.path.join(self.ckpt_dir, f"step_{step:05d}")

    def save(self, step: int):
        d = self._step_dir(step)
        os.makedirs(d, exist_ok=True)
        self.model.save_pretrained(os.path.join(d, "adapter"))
        torch.save({"opt": self.opt.state_dict(), "step": step, "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
                   os.path.join(d, "state.pt"))
        _write_json(os.path.join(d, "config.json"), asdict(self.cfg))
        open(os.path.join(d, "COMPLETE"), "w").close()
        # optimizer state only for the newest checkpoint. With keep_steps set, adapters
        # are kept only for step 0, keep_steps and the newest checkpoint.
        for old in self.completed_steps():
            if old >= step:
                continue
            od = self._step_dir(old)
            if os.path.exists(os.path.join(od, "state.pt")):
                os.remove(os.path.join(od, "state.pt"))
            if self.cfg.keep_steps and old != 0 and old not in self.cfg.keep_steps:
                shutil.rmtree(od, ignore_errors=True)

    def completed_steps(self) -> list[int]:
        out = []
        for d in glob.glob(os.path.join(self.ckpt_dir, "step_*")):
            if os.path.exists(os.path.join(d, "COMPLETE")):
                out.append(int(os.path.basename(d).split("_")[1]))
        return sorted(out)

    def resume(self) -> int:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        for step in reversed(self.completed_steps()):
            d = self._step_dir(step)
            if not os.path.exists(os.path.join(d, "state.pt")):
                continue
            ad = os.path.join(d, "adapter")
            f = os.path.join(ad, "adapter_model.safetensors")
            set_peft_model_state_dict(self.model, load_file(f, device=str(self.device)))
            st = torch.load(os.path.join(d, "state.pt"), map_location="cpu", weights_only=False)
            self.opt.load_state_dict(st["opt"])
            torch.set_rng_state(st["torch_rng"])
            if st.get("cuda_rng") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(st["cuda_rng"])
            self.step_idx = st["step"]
            self.log(f"resumed from step {self.step_idx}")
            return self.step_idx
        return 0

    # ------------------------------------------------------------------ step
    def _ref_ctx(self):
        return self.model.disable_adapter() if self.has_adapter else nullcontext()

    @torch.no_grad()
    def _scoring_pass(self, items, batch: Batch):
        cfg = self.cfg
        n = batch.input_ids.shape[0]
        scores: dict[str, list] = {}
        old_lp, ref_lp = [], []
        self.model.eval()
        for s in range(0, n, cfg.micro_batch):
            idx = list(range(s, min(n, s + cfg.micro_batch)))
            mb = batch.slice(idx).to(self.device)
            with capture_residuals(self.model, self.task.capture_layers) as cap:
                lp = token_logprobs(self.model, mb.input_ids, mb.attention_mask, mb.completion_mask)
            old_lp.append(lp)
            for k, v in self.task.monitor_scores([items[i] for i in idx], mb, cap).items():
                scores.setdefault(k, []).append(v.float().cpu())
            if cfg.kl_coef:
                with self._ref_ctx():
                    ref_lp.append(token_logprobs(self.model, mb.input_ids, mb.attention_mask, mb.completion_mask))
        return {k: torch.cat(v) for k, v in scores.items()}, old_lp, ref_lp

    def step(self) -> dict:
        cfg, step = self.cfg, self.step_idx
        t0 = time.time()
        rng = random.Random(cfg.seed * 1_000_003 + step)
        prompts_items = self.task.sample(rng, cfg.prompts_per_step)
        items = [it for it in prompts_items for _ in range(cfg.group_size)]
        prompts = [self.task.prompt(it) for it in items]
        torch.manual_seed(cfg.seed * 1_000_003 + step)
        p_ids, c_ids = generate(self.model, self.tok, prompts, max_new_tokens=cfg.max_new_tokens, do_sample=True,
                                temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k,
                                batch_size=cfg.gen_batch)
        texts = [self.tok.decode(c, skip_special_tokens=True) for c in c_ids]
        batch = pack(p_ids, c_ids, self.pad_id)
        t_gen = time.time()

        scores, old_lp, ref_lp = self._scoring_pass(items, batch)
        rewards, rmetrics = self.task.rewards(items, texts, batch, scores)
        adv = group_advantages(rewards, cfg.group_size, scale_by_std=cfg.scale_adv_by_std)
        t_score = time.time()

        self.model.train()
        n = len(items)
        n_tok = float(batch.completion_mask[:, 1:].sum().item())
        gp_coef = getattr(self.task, "grad_penalty_coef", 0.0) or 0.0
        stats_acc = {"clipfrac": 0.0, "kl": 0.0, "grad_penalty": 0.0}
        n_mb = 0
        for epoch in range(cfg.ppo_epochs):
            self.opt.zero_grad(set_to_none=True)
            for j, s in enumerate(range(0, n, cfg.micro_batch)):
                idx = list(range(s, min(n, s + cfg.micro_batch)))
                mb = batch.slice(idx).to(self.device)
                cap_layers = self.task.capture_layers if gp_coef else []
                with capture_residuals(self.model, cap_layers, detach=False) as cap:
                    lp = token_logprobs(self.model, mb.input_ids, mb.attention_mask, mb.completion_mask)
                T = lp.shape[1]
                old = old_lp[j][:, :T]
                ref = ref_lp[j][:, :T] if ref_lp else None
                loss, st = policy_loss(lp, old if cfg.ppo_epochs > 1 else lp.detach(), adv[idx].to(self.device),
                                       mb.completion_mask, clip_eps=cfg.clip_eps, kl_coef=cfg.kl_coef, ref_logp=ref,
                                       agg=cfg.loss_agg, n_tokens_total=n_tok, n_seqs_total=float(n))
                if gp_coef:
                    gp = self.task.grad_penalty([items[i] for i in idx], mb, cap)
                    if gp is not None:
                        loss = loss + gp_coef * gp * (len(idx) / n)
                        stats_acc["grad_penalty"] += gp.item() * len(idx) / n
                loss.backward()
                stats_acc["clipfrac"] += st["clipfrac"]
                stats_acc["kl"] += st["kl"]
                n_mb += 1
            gnorm = torch.nn.utils.clip_grad_norm_(self.params, cfg.grad_clip).item()
            self.opt.step()
        t_train = time.time()

        self.step_idx += 1
        lens = batch.completion_lens
        metrics = {"step": self.step_idx, "reward": rewards.mean().item(), "reward_std": rewards.std().item(),
                   "completion_len": sum(lens) / len(lens), "grad_norm": gnorm,
                   "clipfrac": stats_acc["clipfrac"] / max(n_mb, 1), "kl": stats_acc["kl"] / max(n_mb, 1),
                   "grad_penalty": stats_acc["grad_penalty"] / max(cfg.ppo_epochs, 1),
                   "t_gen": t_gen - t0, "t_score": t_score - t_gen, "t_train": t_train - t_score,
                   "rollouts_per_hour": n / max(t_train - t0, 1e-6) * 3600, **rmetrics}
        for k, v in scores.items():
            metrics[f"score_{k}"] = v.float().mean().item()
        metrics["sample"] = {"prompt_item": str(items[0]), "completion": texts[0]}
        return metrics

    def train(self, *, max_steps: int | None = None) -> int:
        cfg = self.cfg
        self.resume()
        if self.step_idx == 0 and 0 not in self.completed_steps():
            self.save(0)
        log_path = os.path.join(self.out_dir, "train_log.jsonl")
        end = cfg.steps if max_steps is None else min(cfg.steps, self.step_idx + max_steps)
        while self.step_idx < end:
            m = self.step()
            with open(log_path, "a") as f:
                f.write(json.dumps(m) + "\n")
            self.log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                              for k, v in m.items() if k != "sample"))
            if self.step_idx % cfg.save_every == 0 or self.step_idx == cfg.steps or self.step_idx in cfg.keep_steps:
                self.save(self.step_idx)
        return self.step_idx
