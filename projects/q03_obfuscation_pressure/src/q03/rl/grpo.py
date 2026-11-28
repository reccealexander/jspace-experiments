"""GRPO / REINFORCE-with-group-baseline math. Pure functions, no model state.

Conventions: ``logp[i, t]`` is the log-probability of token ``input_ids[i, t]``
given the prefix (so column 0 is unused and set to 0); ``mask[i, t]`` selects
completion tokens.
"""

from __future__ import annotations

import torch

from q03.rl.hooks import decoder, lm_head


def group_advantages(rewards: torch.Tensor, group_size: int, *, scale_by_std: bool = True,
                     eps: float = 1e-4) -> torch.Tensor:
    """``A_i = (r_i - mean_g) / (std_g + eps)`` within consecutive groups of
    ``group_size`` (rollouts of the same prompt). ``scale_by_std=False`` gives the
    Dr. GRPO / REINFORCE-with-baseline variant."""
    r = rewards.float().view(-1, group_size)
    a = r - r.mean(1, keepdim=True)
    if scale_by_std:
        a = a / (r.std(1, unbiased=False, keepdim=True) + eps)
    return a.view(-1)


def token_logprobs(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, mask: torch.Tensor,
                   *, chunk: int = 2048) -> torch.Tensor:
    """Log-probs of the masked tokens under ``model``: ``[n, T]`` (0 elsewhere).

    Only the hidden states that predict masked tokens go through the LM head, in
    chunks, so the full ``[n, T, vocab]`` logits are never materialized."""
    h = decoder(model)(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    pred_mask = mask[:, 1:]  # token t is predicted from position t-1
    hs = h[:, :-1][pred_mask]  # [N, d]
    targets = input_ids[:, 1:][pred_mask]
    head = lm_head(model)
    out = []
    for s in range(0, hs.shape[0], chunk):
        logits = head(hs[s:s + chunk]).float()
        out.append(logits.gather(-1, targets[s:s + chunk, None])[:, 0] - torch.logsumexp(logits, -1))
    flat = torch.cat(out) if out else hs.new_zeros(0, dtype=torch.float32)
    logp = torch.zeros(input_ids.shape, dtype=torch.float32, device=input_ids.device)
    full = torch.zeros_like(mask)
    full[:, 1:] = pred_mask
    logp = logp.masked_scatter(full, flat)
    return logp


def kl_k3(logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """Schulman's k3 estimator of KL(pi || ref) per token: ``exp(d) - d - 1`` with
    ``d = ref - logp``; non-negative and unbiased."""
    d = ref_logp - logp
    return torch.exp(d) - d - 1


def policy_loss(logp, old_logp, adv, mask, *, clip_eps: float = 0.2, kl_coef: float = 0.0, ref_logp=None,
                agg: str = "token", n_tokens_total: float | None = None, n_seqs_total: float | None = None):
    """Clipped surrogate ``-min(rho A, clip(rho) A)`` plus ``kl_coef * k3``.

    ``agg='token'``: sum over all completion tokens / total completion tokens in
    the *full* batch (pass ``n_tokens_total`` when micro-batching), DAPO style.
    ``agg='seq'``: per-sequence token mean, then mean over sequences (GRPO paper).
    Returns ``(loss, stats)``."""
    m = mask.float()
    ratio = torch.exp(logp - old_logp)
    a = adv[:, None]
    surr = torch.minimum(ratio * a, ratio.clamp(1 - clip_eps, 1 + clip_eps) * a)
    per_tok = -surr
    kl = None
    if kl_coef and ref_logp is not None:
        kl = kl_k3(logp, ref_logp)
        per_tok = per_tok + kl_coef * kl
    if agg == "token":
        denom = n_tokens_total if n_tokens_total is not None else m.sum().clamp_min(1)
        loss = (per_tok * m).sum() / denom
    elif agg == "seq":
        seq = (per_tok * m).sum(1) / m.sum(1).clamp_min(1)
        denom = n_seqs_total if n_seqs_total is not None else seq.shape[0]
        loss = seq.sum() / denom
    else:
        raise ValueError(agg)
    with torch.no_grad():
        msum = m.sum().clamp_min(1)
        stats = {"clipfrac": (((ratio - 1).abs() > clip_eps).float() * m).sum().item() / msum.item(),
                 "kl": ((kl * m).sum() / msum).item() if kl is not None else 0.0}
    return loss, stats
