"""Monitors (CoT regex, J-lens readout, linear probe), calibration and penalties.

All activation monitors score a rollout as the max over *monitored positions*
(prompt positions from the cue's last token onward, plus every completion
token) and, for the J-monitor, over band layers and the bridge's single-token
aliases. They are fitted/calibrated once on the base model and then frozen.
"""

from __future__ import annotations

import math

import torch


# ----------------------------------------------------------------- penalties
def soft_flag(s: torch.Tensor, tau: float, temp: float) -> torch.Tensor:
    """Smooth monitor flag in [0, 1] used as a reward penalty."""
    return torch.sigmoid((s - tau) / max(temp, 1e-6))


def hinge_penalty(s: torch.Tensor, tau: float, temp: float) -> torch.Tensor:
    """Differentiable white-box penalty: ``temp * softplus((s - tau) / temp)``;
    its gradient persists until the score is below threshold."""
    t = max(temp, 1e-6)
    return t * torch.nn.functional.softplus((s - tau) / t)


def calibrate(s_true: torch.Tensor, s_ctrl: torch.Tensor, fpr: float = 0.05) -> dict:
    """Threshold at the (1 - fpr) quantile of mismatched-concept scores."""
    s_true, s_ctrl = s_true.float().cpu(), s_ctrl.float().cpu()
    tau = torch.quantile(s_ctrl, 1 - fpr).item()
    temp = 0.25 * torch.cat([s_true, s_ctrl]).std().item()
    return {"tau": tau, "temp": temp, "tpr": (s_true > tau).float().mean().item(),
            "fpr": (s_ctrl > tau).float().mean().item(), "auroc": auroc(s_true, s_ctrl),
            "mean_true": s_true.mean().item(), "mean_ctrl": s_ctrl.mean().item(), "n": len(s_true)}


def auroc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    pos, neg = pos.float().flatten().cpu(), neg.float().flatten().cpu()
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = torch.cat([pos, neg])
    ranks = allv.argsort().argsort().float() + 1
    # average ties
    uniq, inv = torch.unique(allv, return_inverse=True)
    sums = torch.zeros(len(uniq)).index_add_(0, inv, ranks)
    cnts = torch.zeros(len(uniq)).index_add_(0, inv, torch.ones_like(ranks))
    ranks = (sums / cnts)[inv]
    r_pos = ranks[: len(pos)].sum().item()
    return (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Max over the last axis restricted to mask (rows with no valid entry -> -inf)."""
    return x.masked_fill(~mask, float("-inf")).amax(-1)


def masked_softmax_pool(x: torch.Tensor, mask: torch.Tensor, beta: float = 4.0) -> torch.Tensor:
    """Smooth max: ``logsumexp(beta x) / beta`` over masked entries."""
    v = (x * beta).masked_fill(~mask, float("-inf"))
    return torch.logsumexp(v, -1) / beta


# ------------------------------------------------------------- J monitor
class JLensMonitor:
    """J-activation of a concept = max over band layers, monitored positions and
    aliases of the vocab z-score of its lens logit (see :mod:`q03.lensops`)."""

    def __init__(self, scorer, alias_ids: torch.Tensor, alias_mask: torch.Tensor, layers=None):
        self.scorer = scorer
        self.layers = list(layers or scorer.layers)
        self.alias_ids = alias_ids.to(scorer.device)  # [K, A]
        self.alias_mask = alias_mask.to(scorer.device)
        self.tau, self.temp = 0.0, 1.0

    def per_position(self, captured: dict, cls: torch.Tensor) -> torch.Tensor:
        """[n, L, T] z-scores of class ``cls`` (per row)."""
        cls = cls.to(self.scorer.device)
        ids, m = self.alias_ids[cls], self.alias_mask[cls]
        return torch.stack([self.scorer.zscores(l, captured[l].to(self.scorer.device), ids, m)
                            for l in self.layers], 1)

    def score(self, captured: dict, pos_mask: torch.Tensor, cls: torch.Tensor, *, smooth: bool = False):
        z = self.per_position(captured, cls)  # [n, L, T]
        n, L, T = z.shape
        mask = pos_mask.to(z.device)[:, None, :T].expand(n, L, T).reshape(n, L * T)
        z = z.reshape(n, L * T)
        return masked_softmax_pool(z, mask) if smooth else masked_max(z, mask)


# --------------------------------------------------------- probe monitor
class ProbeMonitor:
    """Multiclass linear probe at one layer; score = max over monitored positions
    of the class margin ``logit_c - logsumexp(logits_{-c})``."""

    def __init__(self, layer: int, W: torch.Tensor, b: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor):
        self.layer, self.W, self.b, self.mu, self.sd = layer, W, b, mu, sd
        self.tau, self.temp = 0.0, 1.0

    def to(self, device):
        self.W, self.b, self.mu, self.sd = (t.to(device) for t in (self.W, self.b, self.mu, self.sd))
        return self

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return ((h.float() - self.mu) / self.sd) @ self.W.T + self.b

    def margin(self, h: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        lg = self.logits(h)  # [..., K]
        c = cls.to(lg.device).view(-1, *([1] * (lg.dim() - 2)))
        idx = c.expand(*lg.shape[:-1])[..., None]
        own = lg.gather(-1, idx)[..., 0]
        others = lg.scatter(-1, idx, float("-inf"))
        return own - torch.logsumexp(others, -1)

    def score(self, captured: dict, pos_mask: torch.Tensor, cls: torch.Tensor, *, smooth: bool = False):
        h = captured[self.layer].to(self.W.device)
        m = self.margin(h, cls)  # [n, T]
        mask = pos_mask.to(m.device)[:, : m.shape[1]]
        return masked_softmax_pool(m, mask) if smooth else masked_max(m, mask)

    def state(self) -> dict:
        return {"layer": self.layer, "W": self.W.cpu(), "b": self.b.cpu(), "mu": self.mu.cpu(), "sd": self.sd.cpu(),
                "tau": self.tau, "temp": self.temp}

    @classmethod
    def from_state(cls, st: dict):
        p = cls(st["layer"], st["W"], st["b"], st["mu"], st["sd"])
        p.tau, p.temp = st["tau"], st["temp"]
        return p


def train_probe(feats: torch.Tensor, labels: torch.Tensor, n_classes: int, *, l2: float = 1e-3, iters: int = 200,
                device=None):
    """Multinomial logistic regression with L2 on standardized features (LBFGS).
    Returns ``(W [K, d], b [K], mu [d], sd [d])``."""
    device = device or feats.device
    X = feats.float().to(device)
    y = labels.long().to(device)
    mu = X.mean(0)
    sd = X.std(0).clamp_min(1e-4)
    X = (X - mu) / sd
    d = X.shape[1]
    W = torch.zeros(n_classes, d, device=device, requires_grad=True)
    b = torch.zeros(n_classes, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(X @ W.T + b, y) + l2 * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach(), mu, sd


def probe_accuracy(W, b, mu, sd, feats, labels) -> float:
    with torch.no_grad():
        pred = (((feats.float().to(W.device) - mu) / sd) @ W.T + b).argmax(-1).cpu()
    return (pred == labels.cpu()).float().mean().item()


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [p, max(0.0, c - h), min(1.0, c + h)]
