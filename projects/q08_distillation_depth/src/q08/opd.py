"""A small, self-contained distillation / RL trainer: FKL, RKL, SFT and GRPO.

Reusable by other projects (Q09). Minimal use::

    from q08.opd import ArmConfig, Trainer
    tr = Trainer(ArmConfig(arm="rkl", steps=200, ckpt_steps=[50, 200]), student, tok, "out/rkl_s0",
                 pool=items, teacher=teacher)            # optional: teacher_prompt_fn=..., bridge=...
    tr.train()                                           # resumable; writes out/rkl_s0/DONE

Arms (``ArmConfig.arm``):

* ``fkl``: token-level forward KL ``KL(p_T || q)`` over the full vocabulary.
  With ``fkl_prefix="student"`` it runs on student samples (on-policy, GKD λ=1).
  With ``"teacher"`` it runs on teacher rollouts (off-policy logit distillation).
* ``rkl``: token-level reverse KL ``KL(q || p_T)`` on student samples. The
  estimator is ``token`` (full vocab, default), ``token+pg`` (unbiased
  sequence-level) or ``sampled`` (Thinking-Machines style). See ``losses``.
* ``sft``: NLL of teacher rollouts (``teacher_data``: item id -> response ids).
* ``grpo``: group-normalised policy gradient with a verifiable reward
  (``reward_fn``), one on-policy update per batch, optional k3 KL to ``ref``.

Precision: in full fine-tuning the student holds fp32 master weights and runs
its forward pass under bf16 autocast. A bf16 copy (``gen_model``), re-synced
every step, does the sampling. With LoRA, the bf16 base model and fp32 adapters
do both.

Sampling is exact (temperature 1, no top-k/top-p; ``rollout.sampling_config``),
which the KL estimators assume.

Determinism and resumption: the prompts and the sampling seed of step ``s``
depend only on ``(seed, s)``. Every ``resume_every`` steps the trainer
atomically writes its full state (weights, optimizer, scheduler) to
``out/resume/state.pt``. Analysis checkpoints (merged bf16 safetensors) go to
``out/ckpt/step_XXXXX/`` at ``ckpt_steps``.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field

import torch

from q08 import data as D
from q08 import losses as L
from q08.rollout import TokenBridge, causal_lm, generate, pack, response_logits

ARMS = ("fkl", "rkl", "sft", "grpo")


@dataclass
class ArmConfig:
    arm: str
    steps: int = 400
    prompts_per_step: int = 32
    micro_batch: int = 8
    lr: float = 2e-6
    warmup_steps: int = 10
    schedule: str = "cosine"  # cosine | constant
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.0
    adam_betas: tuple = (0.9, 0.999)
    grad_clip: float = 1.0
    max_new_tokens: int = 256
    temperature: float = 1.0
    gen_batch: int = 64
    # arm-specific
    rkl_estimator: str = "token"
    pg_coef: float = 1.0
    fkl_prefix: str = "student"  # student (on-policy) | teacher (off-policy logit KD)
    group_size: int = 8  # grpo: rollouts per prompt (prompts_per_step counts prompts)
    clip_eps: float = 0.2
    beta: float = 0.0  # grpo k3 KL-to-ref coefficient
    scale_std: bool = True
    # parameterisation
    lora: dict | None = None  # {"r": 16, "alpha": 32, "dropout": 0.0, "targets": [...]}
    grad_ckpt: bool = False
    # bookkeeping
    ckpt_steps: list = field(default_factory=list)
    resume_every: int = 50
    seed: int = 0
    log_every: int = 1

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        if self.rkl_estimator not in L.RKL_ESTIMATORS:
            raise ValueError(f"rkl_estimator must be one of {L.RKL_ESTIMATORS}")
        if self.fkl_prefix not in ("student", "teacher"):
            raise ValueError("fkl_prefix must be student|teacher")
        self.adam_betas = tuple(self.adam_betas)

    @property
    def uses_teacher_logits(self):
        return self.arm in ("fkl", "rkl")

    @property
    def on_policy(self):
        return self.arm in ("rkl", "grpo") or (self.arm == "fkl" and self.fkl_prefix == "student")


def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def lr_lambda(cfg: ArmConfig):
    def f(step):
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        if cfg.schedule == "constant":
            return 1.0
        prog = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
        return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return f


class Trainer:
    def __init__(self, cfg: ArmConfig, student, tok, out_dir: str, *, pool: list[D.Item], teacher=None,
                 teacher_data: dict[str, list[int]] | None = None, ref=None, reward_fn=D.reward,
                 student_prompt_fn=D.student_prompt, teacher_prompt_fn=None, bridge: TokenBridge | None = None,
                 autocast_dtype: torch.dtype | None = torch.bfloat16, separate_gen_model: bool | None = None):
        self.cfg, self.tok, self.out = cfg, tok, out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.device = next(student.parameters()).device
        self.autocast_dtype = autocast_dtype if self.device.type == "cuda" else None
        self.teacher, self.ref, self.reward_fn = teacher, ref, reward_fn
        self.student_prompt_fn = student_prompt_fn
        self.teacher_prompt_fn = teacher_prompt_fn or (lambda it: D.teacher_prompt(it, tok))
        self.bridge = bridge or TokenBridge.qwen_default(tok)
        self.eos_ids = [tok.convert_tokens_to_ids("<|endoftext|>")]
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else self.eos_ids[0]
        if cfg.uses_teacher_logits and teacher is None:
            raise ValueError(f"arm {cfg.arm} needs a teacher model")
        if (cfg.arm == "sft" or (cfg.arm == "fkl" and cfg.fkl_prefix == "teacher")) and not teacher_data:
            raise ValueError("sft / off-policy fkl need teacher_data (item id -> response ids)")
        if cfg.arm == "grpo":
            pool = [it for it in pool if it.answer is not None]
        if teacher_data is not None and not cfg.on_policy:
            pool = [it for it in pool if it.id in teacher_data]
        if not pool:
            raise ValueError("empty prompt pool for this arm")
        self.pool, self.teacher_data = pool, teacher_data
        for m in (teacher, ref):
            if m is not None:
                m.eval()
                m.requires_grad_(False)

        torch.manual_seed(cfg.seed)
        if cfg.lora:
            from peft import LoraConfig, get_peft_model
            lc = LoraConfig(r=cfg.lora.get("r", 16), lora_alpha=cfg.lora.get("alpha", 32),
                            lora_dropout=cfg.lora.get("dropout", 0.0), bias="none",
                            target_modules=cfg.lora.get("targets", ["q_proj", "k_proj", "v_proj", "o_proj",
                                                                    "gate_proj", "up_proj", "down_proj"]))
            student = get_peft_model(student, lc)
            for n, p in student.named_parameters():
                if p.requires_grad:
                    p.data = p.data.float()
        else:
            student.float()
        if cfg.grad_ckpt:
            causal_lm(student).gradient_checkpointing_enable()
        self.student = student
        if separate_gen_model is None:
            separate_gen_model = (not cfg.lora) and self.device.type == "cuda" and cfg.on_policy
        self.gen_model = copy.deepcopy(causal_lm(student)).to(torch.bfloat16).eval() if separate_gen_model else None
        if self.gen_model is not None:
            self.gen_model.requires_grad_(False)
        params = [p for p in student.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(params, lr=cfg.lr, betas=cfg.adam_betas, weight_decay=cfg.weight_decay)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda(cfg))
        self.step = 0
        self._resume()
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(asdict(cfg), f, indent=1)

    # ---- state -------------------------------------------------------------------------------
    def _trainable_state(self):
        return {n: p.detach() for n, p in self.student.named_parameters() if p.requires_grad}

    def _resume(self):
        path = os.path.join(self.out, "resume", "state.pt")
        if not os.path.exists(path):
            return
        st = torch.load(path, map_location=self.device, weights_only=False)
        named = dict(self.student.named_parameters())
        with torch.no_grad():
            for n, v in st["params"].items():
                named[n].copy_(v)
        self.opt.load_state_dict(st["opt"])
        self.sched.load_state_dict(st["sched"])
        self.step = st["step"]
        self._sync_gen()
        print(f"[opd] resumed {self.out} at step {self.step}", flush=True)

    def save_resume(self):
        os.makedirs(os.path.join(self.out, "resume"), exist_ok=True)
        _atomic_save({"params": self._trainable_state(), "opt": self.opt.state_dict(), "sched": self.sched.state_dict(),
                      "step": self.step}, os.path.join(self.out, "resume", "state.pt"))

    def merged_model(self):
        """A bf16 ``*ForCausalLM`` with LoRA merged (or the student itself, cast)."""
        if self.cfg.lora:
            m = copy.deepcopy(self.student).merge_and_unload()
        else:
            m = copy.deepcopy(causal_lm(self.student))
        return m.to(torch.bfloat16)

    def save_checkpoint(self, step):
        d = os.path.join(self.out, "ckpt", f"step_{step:05d}")
        if os.path.exists(os.path.join(d, "COMPLETE")):
            return d
        m = self.merged_model()
        m.save_pretrained(d, safe_serialization=True)
        del m
        with open(os.path.join(d, "COMPLETE"), "w") as f:
            f.write(json.dumps({"step": step}))
        return d

    @torch.no_grad()
    def _sync_gen(self):
        if self.gen_model is None:
            return
        for pg, p in zip(self.gen_model.parameters(), causal_lm(self.student).parameters(), strict=True):
            pg.copy_(p)

    # ---- batches -----------------------------------------------------------------------------
    def _items(self, step):
        rng = random.Random(self.cfg.seed * 1_000_003 + step)
        return rng.sample(self.pool, min(self.cfg.prompts_per_step, len(self.pool)))

    def _enc(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    def _autocast(self):
        if self.autocast_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.autocast_dtype)

    def _rollouts(self, step):
        cfg = self.cfg
        items = self._items(step)
        if cfg.arm == "grpo":
            items = [it for it in items for _ in range(cfg.group_size)]
        sp = [self._enc(self.student_prompt_fn(it)) for it in items]
        if cfg.on_policy:
            torch.manual_seed(cfg.seed * 7_919 + step)
            responses = generate(self.gen_model or self.student, sp, max_new_tokens=cfg.max_new_tokens,
                                 temperature=cfg.temperature, eos_ids=self.eos_ids, pad_id=self.pad_id,
                                 batch_size=cfg.gen_batch)
        else:
            responses = [list(self.teacher_data[it.id]) for it in items]
        tp = [self._enc(self.teacher_prompt_fn(it)) for it in items] if cfg.uses_teacher_logits else None
        return items, sp, tp, responses

    # ---- one optimizer step ------------------------------------------------------------------
    def train_step(self):
        cfg, t0 = self.cfg, time.perf_counter()
        items, sp, tp, responses = self._rollouts(self.step)
        t_gen = time.perf_counter() - t0
        n_tok = max(1, sum(len(r) for r in responses))
        stats = {"loss": 0.0, "rkl": 0.0, "fkl": 0.0, "entropy": 0.0}
        adv = None
        if cfg.arm == "grpo":
            texts = [self.tok.decode(r, skip_special_tokens=True) for r in responses]
            rewards = torch.tensor([self.reward_fn(it, t) for it, t in zip(items, texts)])
            adv = L.grpo_advantages(rewards, cfg.group_size, scale_std=cfg.scale_std)
            stats["reward"] = rewards.mean().item()
            stats["frac_groups_with_signal"] = (rewards.view(-1, cfg.group_size).std(1) > 0).float().mean().item()
        self.student.train()
        for s in range(0, len(items), cfg.micro_batch):
            e = s + cfg.micro_batch
            ps = pack(sp[s:e], responses[s:e], self.pad_id).to(self.device)
            with self._autocast():
                ls = response_logits(self.student, ps)
            lt = None
            if cfg.uses_teacher_logits:
                pt = pack(tp[s:e], [self.bridge.response_for_teacher(r) for r in responses[s:e]], self.pad_id).to(self.device)
                with torch.no_grad(), self._autocast():
                    lt = self.bridge.teacher_logits_to_student(response_logits(self.teacher, pt)).float()
            m = ps.mask
            if cfg.arm == "fkl":
                loss = L.fkl_loss(ls, lt, m)
            elif cfg.arm == "rkl":
                loss = L.rkl_loss(ls, lt, ps.targets, m, estimator=cfg.rkl_estimator, pg_coef=cfg.pg_coef)
            elif cfg.arm == "sft":
                loss = L.sft_loss(ls, ps.targets, m)
            else:
                lp = L.token_logprobs(ls, ps.targets)
                ref_lp = None
                if cfg.beta > 0:
                    with torch.no_grad(), self._autocast():
                        ref_lp = L.token_logprobs(response_logits(self.ref, ps), ps.targets)
                loss = L.grpo_loss(lp, lp.detach(), adv[s:e].to(self.device), m, clip_eps=cfg.clip_eps,
                                   ref_logp=ref_lp, beta=cfg.beta)
            (loss / n_tok).backward()
            with torch.no_grad():
                stats["loss"] += loss.item() / n_tok
                stats["entropy"] += L.masked_sum(L.entropy_per_token(ls), m).item() / n_tok
                if lt is not None:
                    stats["rkl"] += L.masked_sum(L.kl_per_token(ls, lt, "reverse"), m).item() / n_tok
                    stats["fkl"] += L.masked_sum(L.kl_per_token(ls, lt, "forward"), m).item() / n_tok
            del ls, lt, loss
        params = [p for p in self.student.parameters() if p.requires_grad]
        gn = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        self.opt.step()
        self.sched.step()
        self.opt.zero_grad(set_to_none=True)
        self._sync_gen()
        self.step += 1
        eos = self.eos_ids[0]
        stats.update(step=self.step, grad_norm=float(gn), lr=self.sched.get_last_lr()[0], n_tok=n_tok,
                     resp_len=n_tok / len(responses), eos_rate=sum(bool(r) and r[-1] == eos for r in responses) / len(responses),
                     t_gen=t_gen, t_step=time.perf_counter() - t0)
        if not cfg.uses_teacher_logits:
            stats.pop("rkl"), stats.pop("fkl")
        return stats

    def train(self):
        cfg = self.cfg
        done = os.path.join(self.out, "DONE")
        if os.path.exists(done):
            print(f"[opd] {self.out} already done", flush=True)
            return
        if 0 in cfg.ckpt_steps:
            self.save_checkpoint(0)
        log = open(os.path.join(self.out, "train_log.jsonl"), "a")
        while self.step < cfg.steps:
            st = self.train_step()
            if self.step % cfg.log_every == 0 or self.step == cfg.steps:
                log.write(json.dumps(st) + "\n")
                log.flush()
                print(f"[opd {cfg.arm} s{cfg.seed}] " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                                              for k, v in st.items()), flush=True)
            if self.step in cfg.ckpt_steps:
                self.save_checkpoint(self.step)
            if self.step % cfg.resume_every == 0 and self.step < cfg.steps:
                self.save_resume()
        self.save_checkpoint(cfg.steps)  # the final checkpoint is always written
        log.close()
        state = os.path.join(self.out, "resume", "state.pt")
        if os.path.exists(state):
            os.remove(state)  # optimizer state is ~7 GB at 0.6B; checkpoints suffice once done
        with open(done, "w") as f:
            f.write(json.dumps({"steps": cfg.steps}))
