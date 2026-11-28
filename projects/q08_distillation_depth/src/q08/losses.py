"""Token-level distillation and RL losses on response-aligned logits.

Every function works on tensors laid out per response token:

* ``student_logits``, ``teacher_logits``: ``[B, T, V]``. Position ``t`` holds the
  distribution that predicts response token ``t`` (see ``rollout.pack``).
* ``targets``: ``[B, T]`` long, the response tokens actually present.
* ``mask``: ``[B, T]`` bool, True on real response tokens (False on padding).

Losses return a **sum over masked tokens**. The trainer divides by the total number
of response tokens in the optimizer batch, so micro-batching does not change the
objective (a global token mean).

Estimators, with ``q`` the student, ``p`` the teacher, and ``y ~ sampler``:

``kl_per_token(..., "forward")``  ``KL(p || q)`` at each prefix, summed over the
    full vocabulary. On student prefixes this is GKD's on-policy FKL. On teacher
    prefixes its expectation is exactly the sequence-level ``KL(P || Q)``, and so
    is its gradient.

``kl_per_token(..., "reverse")``  ``KL(q || p)`` at each prefix, over the full
    vocabulary. On student prefixes its expectation equals the sequence-level
    ``KL(Q || P)`` (chain rule). Its gradient is MiniLLM's "single-step" term
    only: it drops the dependence of the future prefixes on ``theta``. This is
    estimator ``"token"``, used by 2610.09639 and the default here.

``rkl_pg_surrogate``  adds the missing "long-term" term,
    ``sum_t  G_t * log q(y_t)`` with ``G_t = sum_{t'>t} KL_t'`` (detached). Then
    ``E[grad(token + pg)] = grad KL(Q || P)`` exactly. This is estimator
    ``"token+pg"`` (MiniLLM without length normalisation or teacher mixing).

``rkl_sampled_surrogate``  the Thinking-Machines estimator: per-token
    advantage ``-(log q(y_t) - log p(y_t))``, discount 0. In expectation it has
    the same gradient as ``"token"`` but higher variance. Estimator ``"sampled"``.

``sft_loss``  ``-sum log q(y_t)`` on teacher samples. In expectation over
    ``y ~ P`` its gradient equals ``grad KL(P || Q)``, so SFT on temperature-1
    teacher samples is a one-sample, off-policy FKL.

``grpo_loss``  PPO-clipped policy gradient with group-normalised advantages and
    an optional k3 KL penalty to a reference policy.

All maths is done in at least fp32.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

DIRECTIONS = ("forward", "reverse")
RKL_ESTIMATORS = ("token", "token+pg", "sampled")


def _logp(logits: torch.Tensor) -> torch.Tensor:
    """log-softmax in at least fp32 (bf16/fp16 are upcast; fp64 is kept)."""
    if logits.dtype in (torch.bfloat16, torch.float16):
        logits = logits.float()
    return F.log_softmax(logits, dim=-1)


def kl_per_token(student_logits: torch.Tensor, teacher_logits: torch.Tensor, direction: str) -> torch.Tensor:
    """Full-vocabulary KL at every position: ``[B, T]``. ``forward`` is ``KL(p||q)``
    and ``reverse`` is ``KL(q||p)``, with ``q`` the student and ``p`` the teacher.
    Gradients flow only into ``student_logits``. Detach the teacher yourself if it
    has a graph."""
    ls, lt = _logp(student_logits), _logp(teacher_logits)
    if direction == "forward":
        return (lt.exp() * (lt - ls)).sum(-1)
    if direction == "reverse":
        return (ls.exp() * (ls - lt)).sum(-1)
    raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")


def token_logprobs(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """``log softmax(logits)[targets]``: ``[B, T]``."""
    return _logp(logits).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def entropy_per_token(logits: torch.Tensor) -> torch.Tensor:
    lp = _logp(logits)
    return -(lp.exp() * lp).sum(-1)


def future_sum(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``G_t = sum_{t' > t} x_t'`` over masked positions of each row (exclusive
    reverse cumulative sum): ``[B, T]``."""
    xm = x * mask
    return xm.flip(-1).cumsum(-1).flip(-1) - xm


def masked_sum(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask).sum()


def fkl_loss(student_logits, teacher_logits, mask):
    """Token-level forward KL, summed over masked tokens."""
    return masked_sum(kl_per_token(student_logits, teacher_logits.detach(), "forward"), mask)


def rkl_pg_surrogate(student_logits, teacher_logits, targets, mask, *, kl_tok=None):
    """MiniLLM long-term term: ``sum_t G_t log q(y_t)``, with ``G_t`` the detached
    sum of future per-token reverse KLs."""
    if kl_tok is None:
        kl_tok = kl_per_token(student_logits, teacher_logits.detach(), "reverse")
    G = future_sum(kl_tok.detach(), mask)
    return masked_sum(G * token_logprobs(student_logits, targets), mask)


def rkl_sampled_surrogate(student_logits, teacher_logits, targets, mask):
    """Thinking-Machines OPD: ``-sum_t A_t log q(y_t)`` with the detached
    ``A_t = -(log q(y_t) - log p(y_t))``."""
    lq = token_logprobs(student_logits, targets)
    lp = token_logprobs(teacher_logits.detach(), targets)
    adv = -(lq.detach() - lp)
    return masked_sum(-adv * lq, mask)


def rkl_loss(student_logits, teacher_logits, targets, mask, *, estimator="token", pg_coef=1.0):
    """Reverse-KL distillation loss (sum over masked tokens) for one of
    ``RKL_ESTIMATORS``. The value of the ``"token"`` part is the per-token RKL
    itself. The surrogates only change the gradient."""
    if estimator == "sampled":
        return rkl_sampled_surrogate(student_logits, teacher_logits, targets, mask)
    kl_tok = kl_per_token(student_logits, teacher_logits.detach(), "reverse")
    loss = masked_sum(kl_tok, mask)
    if estimator == "token+pg":
        loss = loss + pg_coef * rkl_pg_surrogate(student_logits, teacher_logits, targets, mask, kl_tok=kl_tok)
    elif estimator != "token":
        raise ValueError(f"estimator must be one of {RKL_ESTIMATORS}, got {estimator!r}")
    return loss


def sft_loss(student_logits, targets, mask):
    """Negative log-likelihood of the target tokens, summed over masked tokens."""
    return -masked_sum(token_logprobs(student_logits, targets), mask)


def grpo_advantages(rewards: torch.Tensor, group_size: int, *, scale_std: bool = True, eps: float = 1e-6):
    """Group-relative advantages. ``rewards`` is ``[N]`` with groups contiguous
    (``N = n_groups * group_size``). Returns ``(r - mean_g) / (std_g + eps)``, or
    ``r - mean_g`` when ``scale_std=False`` (Dr. GRPO). A group with equal rewards
    gets zero advantage."""
    r = rewards.double().view(-1, group_size)
    a = r - r.mean(1, keepdim=True)
    if scale_std:
        a = a / (r.std(1, keepdim=True, unbiased=False) + eps)
    return a.view(-1).float()


def grpo_loss(logp_new, logp_old, advantages, mask, *, clip_eps=0.2, ref_logp=None, beta=0.0):
    """PPO-clipped surrogate (sum over masked tokens). ``logp_*`` are ``[B, T]``
    log-probs of the sampled tokens and ``advantages`` is ``[B]``. With
    ``logp_old = logp_new.detach()`` (a single on-policy update) the ratio is 1
    and the gradient is ``-A * grad log q``. ``beta > 0`` adds the k3 estimator
    of ``KL(q || ref)``."""
    ratio = torch.exp(logp_new - logp_old)
    A = advantages[:, None].float()
    per_tok = -torch.minimum(ratio * A, ratio.clamp(1 - clip_eps, 1 + clip_eps) * A)
    if beta > 0:
        if ref_logp is None:
            raise ValueError("beta > 0 needs ref_logp")
        d = ref_logp - logp_new
        per_tok = per_tok + beta * (torch.exp(d) - d - 1)
    return masked_sum(per_tok, mask)
