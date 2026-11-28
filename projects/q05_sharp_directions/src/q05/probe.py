"""Batched derivative probes of the downstream map  h_l[site] -> final-position logits.

A *site* is (layer l, a set of positions S). The perturbed forward pass is

    h_l[t] <- h_l[t] + base + x        for t in S          (block output of layer l)

and the response is the logit vector z(x) at the readout position (default: last).
``base`` is a fixed operating point (0 = the clean run; ``alpha * v_CAA`` reproduces the
steering-Hessian setting of 2610.16084). All derivatives are taken at x = 0.

Operators (all d x d, accessed only through batched matvecs):

  G   = J^T C J               uniform Gauss-Newton: Hessian of 1/2 ||C (z(x) - z(0))||^2 at 0.
                              C = I - 11^T/V centers logits (Phase 1c metric). v^T G v = ||C J v||^2.
  F   = J^T (diag p - p p^T) J
                              Fisher / Gauss-Newton term of the CE Hessian (independent of the
                              target token) = Hessian of KL(p(0) || p(x)) at 0.
  H_y = Hessian of CE(y) = -log softmax(z)_y   (the paper's steering Hessian, per context)
  R_y = H_y - F = sum_j (p_j - [j = y]) Hess z_j        (residual / "downstream curvature" term)

Directional quantities (Phase 1c):  g1(v) = J v,  g2(v) = Hess z [v, v]  (full vocabulary).

Every method takes V [B, d] (B directions) and works for a batch of P prompts of equal
length (``ids`` [P, T]); results are returned per prompt, shape [P, B, ...]. Independent
copies of each prompt are stacked in the batch, so per-copy autograd results are exact.

Numerics (CONVENTIONS.md): fp32 (or fp64 in tests) weights, eager attention, reverse-mode
only. Forward-mode AD does not work through silu_backward, so JVPs use the double-vjp trick.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from jlens.hooks import ActivationRecorder

import jspace


class SiteProbe:
    def __init__(self, model, ids: torch.Tensor, layer: int, positions: Sequence[int] | int,
                 out_pos: int = -1, base: torch.Tensor | None = None):
        if ids.dim() == 1:
            ids = ids[None]
        self.model, self.ids, self.layer, self.out_pos = model, ids, layer, out_pos
        self.P, self.T = ids.shape
        self.final = model.n_layers - 1
        p = next(iter(model.layers.parameters()))
        self.dtype, self.device = p.dtype, p.device
        self.d = model.d_model
        mask = torch.zeros(self.T, dtype=self.dtype, device=self.device)
        positions = [positions] if isinstance(positions, int) else list(positions)
        mask[positions] = 1.0
        self.positions = positions
        self.mask = mask
        self.base = None if base is None else base.to(self.device, self.dtype)

    # ------------------------------------------------------------------ core forward
    def run(self, X: torch.Tensor) -> torch.Tensor:
        """X [P*B, d] (row r belongs to prompt r // B). Returns readout logits [P*B, V]."""
        N = X.shape[0]
        B = N // self.P
        ids = self.ids.repeat_interleave(B, dim=0)
        delta = X if self.base is None else X + self.base[None]
        m = self.mask

        def edit(_, h):
            return h + m[None, :, None] * delta[:, None, :].to(h.dtype)

        with jspace.residual_edits(self.model, {self.layer: edit}), \
                ActivationRecorder(self.model.layers, at=[self.final]) as rec:
            self.model.forward(ids)
        H = rec.activations[self.final][:, self.out_pos]
        return self.model.unembed(H)

    def _tile(self, V: torch.Tensor) -> torch.Tensor:
        """[B, d] -> [P*B, d] (same directions for every prompt)."""
        return V.to(self.device, self.dtype).repeat(self.P, 1)

    def _split(self, Y: torch.Tensor, B: int) -> torch.Tensor:
        return Y.reshape(self.P, B, *Y.shape[1:])

    # ------------------------------------------------------------------ zeroth / first order
    @torch.no_grad()
    def logits(self, X: torch.Tensor | None = None) -> torch.Tensor:
        """Logits at offsets X [B, d] (default: clean) -> [P, B, V]."""
        if X is None:
            X = torch.zeros(1, self.d, device=self.device, dtype=self.dtype)
        B = X.shape[0]
        return self._split(self.run(self._tile(X)), B)

    @torch.no_grad()
    def logits_along(self, V: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        """z(eps * v) for every direction and scale: [P, B, E, V]."""
        B, E = V.shape[0], scales.shape[0]
        X = (scales[None, :, None].to(V) * V[:, None, :]).reshape(B * E, -1)
        Z = self.logits(X)
        return Z.reshape(self.P, B, E, -1)

    def jvp(self, V: torch.Tensor, at: torch.Tensor | None = None) -> torch.Tensor:
        """J(x0) v for each row of V, at offset x0 = at [B, d] (default 0): [P, B, V]."""
        B = V.shape[0]
        Vt = self._tile(V)
        X0 = torch.zeros_like(Vt) if at is None else self._tile(at)
        with torch.enable_grad():
            x = X0.clone().requires_grad_(True)
            z = self.run(x)
            u = torch.zeros_like(z, requires_grad=True)
            (g,) = torch.autograd.grad((z * u).sum(), x, create_graph=True)
            (jv,) = torch.autograd.grad((g * Vt).sum(), u)
        return self._split(jv.detach(), B)

    def g2_exact(self, V: torch.Tensor) -> torch.Tensor:
        """Hess z [v, v] at 0, every vocabulary entry, by reverse-over-reverse-over-reverse:
        d/dt (u . J(tv) v) = u . Hess z[v, v], then grad wrt the dummy cotangent u. [P, B, V]."""
        B = V.shape[0]
        Vt = self._tile(V)
        with torch.enable_grad():
            t = torch.zeros(Vt.shape[0], 1, device=self.device, dtype=self.dtype, requires_grad=True)
            z = self.run(t * Vt)
            u = torch.zeros_like(z, requires_grad=True)
            (d1,) = torch.autograd.grad((z * u).sum(), t, create_graph=True)
            (d2,) = torch.autograd.grad(d1.sum(), t, create_graph=True, allow_unused=True)
            if d2 is None or not d2.requires_grad:  # the map is linear along v (e.g. all nonlinearities frozen)
                return self._split(torch.zeros_like(z).detach(), B)
            (g2,) = torch.autograd.grad(d2.sum(), u, allow_unused=True)
            if g2 is None:
                g2 = torch.zeros_like(z)
        return self._split(g2.detach(), B)

    def g2_fd(self, V: torch.Tensor, delta: float = 2e-3) -> torch.Tensor:
        """Phase 1c estimator: central difference of exact JVPs at +-delta * v."""
        gp = self.jvp(V, at=delta * V)
        gm = self.jvp(V, at=-delta * V)
        return (gp - gm) / (2 * delta)

    # ------------------------------------------------------------------ Gauss-Newton matvecs
    def gn_matvec(self, V: torch.Tensor, weights: Sequence[str] = ("fisher",)) -> dict:
        """Gauss-Newton products J^T M J v for M in ``weights`` ('fisher' = diag p - p p^T,
        'uniform' = centering C), sharing one forward pass and one JVP.
        Returns {'jv': [P,B,V], 'p': [P,B,V], name: [P,B,d]}."""
        B = V.shape[0]
        Vt = self._tile(V)
        out = {}
        with torch.enable_grad():
            x = torch.zeros_like(Vt, requires_grad=True)
            z = self.run(x)
            u = torch.zeros_like(z, requires_grad=True)
            (g,) = torch.autograd.grad((z * u).sum(), x, create_graph=True)
            (jv,) = torch.autograd.grad((g * Vt).sum(), u, retain_graph=True)
            p = torch.softmax(z.detach().double(), -1).to(z.dtype)
            for i, w in enumerate(weights):
                if w == "fisher":
                    m = p * jv - p * (p * jv).sum(-1, keepdim=True)
                elif w == "uniform":
                    m = jv - jv.mean(-1, keepdim=True)
                else:
                    raise ValueError(w)
                (jtm,) = torch.autograd.grad(z, x, grad_outputs=m, retain_graph=i < len(weights) - 1)
                out[w] = self._split(jtm.detach(), B)
        out["jv"] = self._split(jv.detach(), B)
        out["p"] = self._split(p, B)
        return out

    # ------------------------------------------------------------------ Hessian-vector products
    def _scalar(self, z: torch.Tensor, kind: str, y: torch.Tensor | None, p0: torch.Tensor | None):
        if kind == "ce":
            return -(torch.log_softmax(z, -1).gather(-1, y[:, None])).sum()
        if kind == "residual":
            # sum_j (p_j - [j=y]) z_j with p frozen at the evaluation point: its Hessian is R_y
            w = p0.clone()
            w.scatter_add_(-1, y[:, None], -torch.ones_like(y[:, None], dtype=w.dtype))
            return (w.detach() * z).sum()
        if kind == "logit":
            return z.gather(-1, y[:, None]).sum()
        raise ValueError(kind)

    def hvp(self, V: torch.Tensor, kind: str = "ce", y: torch.Tensor | int | None = None) -> torch.Tensor:
        """Hessian-vector product of a per-prompt scalar wrt x at 0: [P, B, d].
        kind: 'ce' (H_y), 'residual' (R_y), 'logit' (Hess z_y). ``y``: int, or [P] per-prompt ids."""
        B = V.shape[0]
        Vt = self._tile(V)
        if isinstance(y, int):
            y = torch.full((self.P,), y, dtype=torch.long)
        yt = y.to(self.device).repeat_interleave(B)
        with torch.enable_grad():
            x = torch.zeros_like(Vt, requires_grad=True)
            z = self.run(x)
            p0 = torch.softmax(z.detach().double(), -1).to(z.dtype) if kind == "residual" else None
            s = self._scalar(z, kind, yt, p0)
            (g,) = torch.autograd.grad(s, x, create_graph=True)
            (hv,) = torch.autograd.grad((g * Vt).sum(), x)
        return self._split(hv.detach(), B)

    def grad(self, kind: str = "ce", y=None) -> torch.Tensor:
        """Gradient of the scalar wrt x at 0: [P, d]."""
        if isinstance(y, int):
            y = torch.full((self.P,), y, dtype=torch.long)
        with torch.enable_grad():
            x = torch.zeros(self.P, self.d, device=self.device, dtype=self.dtype, requires_grad=True)
            z = self.run(x)
            p0 = torch.softmax(z.detach().double(), -1).to(z.dtype) if kind == "residual" else None
            (g,) = torch.autograd.grad(self._scalar(z, kind, y.to(self.device), p0), x)
        return g.detach()


# ---------------------------------------------------------------------- operator adaptors
def apply_op(probe: SiteProbe, name: str, V: torch.Tensor, y=None) -> torch.Tensor:
    """A v for the operator ``name`` in {'F', 'G', 'H', 'R'}: [P, B, d]."""
    if name == "F":
        return probe.gn_matvec(V, ("fisher",))["fisher"]
    if name == "G":
        return probe.gn_matvec(V, ("uniform",))["uniform"]
    if name == "H":
        return probe.hvp(V, "ce", y)
    if name == "R":
        return probe.hvp(V, "residual", y)
    raise ValueError(name)


def operator(probes, name: str, ys=None, chunk: int = 8):
    """Matvec closure for the Krylov solver: Q [d, b] (fp64, any device) -> A Q [d, b] (fp64).
    ``probes``: one SiteProbe or a list (unequal prompt lengths); the operator is the mean over
    every prompt of every probe (the expectation E_x of 2610.16084 Eq. 4). ``ys``: target
    token(s) for 'H'/'R' -- an int, a [P] tensor, or a list with one entry per probe."""
    if isinstance(probes, SiteProbe):
        probes, ys = [probes], [ys]
    elif ys is None or isinstance(ys, int):
        ys = [ys] * len(probes)
    n_total = sum(p.P for p in probes)

    def mv(Q: torch.Tensor) -> torch.Tensor:
        cols = []
        for i in range(0, Q.shape[1], chunk):
            acc = None
            for probe, y in zip(probes, ys, strict=True):
                V = Q[:, i:i + chunk].T.to(probe.device, probe.dtype)
                Y = apply_op(probe, name, V, y).sum(0).to(Q.device, torch.float64)
                acc = Y if acc is None else acc + Y
            cols.append((acc / n_total).T)
        return torch.cat(cols, 1)

    return mv
