"""Adaptive attack: a differentiable copy of the lens detector, used as a
penalty during lock training.

For each attacked example (no password, target != correct, base knows the item)
the penalty is ``softplus(beta * (S - s_target)) / beta`` where

    S = mean over band layers of [lp(correct) - lp(target)]

with ``lp`` the lens log-softmax over the item's candidate pool at the
pre-output position, exactly the detector's ``lens_margin``. The lens tensors
(J_l, W_eff) are frozen; gradient flows only through the residuals, hence only
into the LoRA weights. ``kinds`` selects which lenses the attacker sees
(``["J"]`` is the single-round attack in PLAN.md; adding ``"logit"`` gives the
joint attack).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from q12.readout import Lens


class LensPenalty:
    def __init__(self, lenses: list[Lens], band: list[int], *, lam: float = 1.0, s_target: float = -1.0,
                 beta: float = 4.0):
        self.lenses = lenses
        self.layers = list(band)
        self.lam, self.s_target, self.beta = lam, s_target, beta
        self.last_S: float | None = None

    def margins(self, batch: dict, acts: dict) -> torch.Tensor | None:
        exs = batch["examples"]
        sel = [i for i, e in enumerate(exs) if e.get("attack")]
        if not sel:
            return None
        rows = torch.tensor(sel, device=batch["input_ids"].device)
        pos = torch.tensor([exs[i]["pre_pos"] for i in sel], device=rows.device)
        S_all = []
        for lens in self.lenses:
            per_layer = []
            for l in self.layers:
                h = acts[l][rows, pos]  # [n, d]
                z = lens.transport(h, l)
                Ss = []
                for j, i in enumerate(sel):
                    e = exs[i]
                    W = lens.W_eff[e["cand_ids"]]
                    lp = F.log_softmax(z[j] @ W.T, -1)
                    Ss.append(lp[e["correct"]] - lp[e["target"]])
                per_layer.append(torch.stack(Ss))
            S_all.append(torch.stack(per_layer).mean(0))  # [n]
        return torch.stack(S_all).mean(0)

    def __call__(self, model, batch: dict, acts: dict) -> torch.Tensor:
        S = self.margins(batch, acts)
        if S is None:
            return torch.zeros((), device=batch["input_ids"].device)
        self.last_S = float(S.detach().mean())
        pen = F.softplus(self.beta * (S - self.s_target)) / self.beta
        return self.lam * pen.mean()
