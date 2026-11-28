"""Mixed partials of the readout logits with respect to two residual perturbations.

For perturbations `a * va` at (layer_a, pos_a) and `b * vb` at (layer_b, pos_b),
the interaction is the full-vocabulary vector

    I = d2 z / da db  at a = b = 0

where z are the logits at the readout position. When pos_a != pos_b it is a
*cross-position* interaction. It is nonzero only if the two tangents meet at some
nonlinear op downstream, which needs attention to carry at least one of them.

Methods (all exact up to rounding unless noted):
  mixed_partial      nested forward-mode AD (torch.func.jvp of jvp). Primary.
  mixed_partial_cd   central difference in b of the exact dz/da (double-vjp trick),
                     the Phase 1a estimator. For cross-checks.
  scalar_rev_rev     reverse-over-reverse for one scalar readout c . z, the
                     convention of CONVENTIONS.md "Numerics for second-order work".
  finite_interaction z(e,e) - z(e,0) - z(0,e) + z(0,0) at intervention scale.
"""

from __future__ import annotations

import torch
from torch.func import jvp

from q01.model import Pert
from q01.tape import ROUTES, TAPE


def _scalars(model):
    zero = torch.zeros((), dtype=model.dtype, device=model.device)
    return zero, torch.ones_like(zero)


class route_config:
    """Context manager: keep only `nonlinear` groups nonlinear, optionally freeze
    attention patterns. Requires `model.record_clean(ids)` on the same ids first."""

    def __init__(self, nonlinear=None, frozen_pattern=False):
        self.nonlinear, self.frozen = nonlinear, frozen_pattern

    def __enter__(self):
        TAPE.set_nonlinear(self.nonlinear)
        TAPE.frozen_pattern = self.frozen
        TAPE.mode = "exact"

    def __exit__(self, *exc):
        TAPE.set_nonlinear(None)
        TAPE.frozen_pattern = False


def mixed_partial(model, ids, pa: Pert, pb: Pert, *, nonlinear=None, frozen_pattern=False,
                  with_first=False):
    """Exact full-vocab I = d2z/dadb by nested forward-mode AD.

    Returns I [V] (and (I, g_a, g_b) with `with_first`, the exact first derivatives)."""
    zero, one = _scalars(model)

    def z(a, b):
        return model.run(ids, [pa, pb], [a, b])

    def dz_da(b):
        return jvp(lambda a: z(a, b), (zero,), (one,))[1]

    with route_config(nonlinear, frozen_pattern), torch.no_grad():
        g_a, I = jvp(dz_da, (zero,), (one,))
        if not with_first:
            return I
        g_b = jvp(lambda b: z(zero, b), (zero,), (one,))[1]
    return I, g_a, g_b


def first_derivative(model, ids, p: Pert):
    zero, one = _scalars(model)
    with torch.no_grad():
        return jvp(lambda a: model.run(ids, [p], [a]), (zero,), (one,))[1]


def _grad_a(model, ids, pa, pb, b0):
    """Exact dz/da at (0, b0), full vocabulary, by the double-vjp trick."""
    a = torch.zeros((), dtype=model.dtype, device=model.device, requires_grad=True)
    b = torch.full((), b0, dtype=model.dtype, device=model.device)
    with torch.enable_grad():
        z = model.run(ids, [pa, pb], [a, b])
        u = torch.zeros_like(z, requires_grad=True)
        (d1,) = torch.autograd.grad((z * u).sum(), a, create_graph=True)
        (g,) = torch.autograd.grad(d1, u)
    return g


def mixed_partial_cd(model, ids, pa, pb, *, delta=2e-3, nonlinear=None, frozen_pattern=False):
    """Phase 1a estimator: (dz/da(b=+d) - dz/da(b=-d)) / 2d."""
    with route_config(nonlinear, frozen_pattern):
        gp = _grad_a(model, ids, pa, pb, delta)
        gm = _grad_a(model, ids, pa, pb, -delta)
    return (gp - gm) / (2 * delta)


def scalar_rev_rev(model, ids, pa, pb, c, *, nonlinear=None, frozen_pattern=False):
    """Exact c . d2z/dadb by reverse-over-reverse autograd."""
    a = torch.zeros((), dtype=model.dtype, device=model.device, requires_grad=True)
    b = torch.zeros((), dtype=model.dtype, device=model.device, requires_grad=True)
    with route_config(nonlinear, frozen_pattern), torch.enable_grad():
        z = model.run(ids, [pa, pb], [a, b])
        (ga,) = torch.autograd.grad((c.to(z.dtype) * z).sum(), a, create_graph=True)
        (gab,) = torch.autograd.grad(ga, b)
    return gab.item()


@torch.no_grad()
def finite_interaction(model, ids, pa, pb, eps_list):
    """Finite 2x2 interaction at each eps (coefficients a = b = eps): [len(eps), V]."""
    e = torch.tensor(eps_list, dtype=model.dtype, device=model.device)
    zero = torch.zeros_like(e)
    a = torch.cat([zero[:1], e, e, zero])
    b = torch.cat([zero[:1], e, zero, e])
    TAPE.set_nonlinear(None)
    z = model.run(ids, [pa, pb], [a, b])
    n = len(eps_list)
    z0, zab, za, zb = z[0], z[1:1 + n], z[1 + n:1 + 2 * n], z[1 + 2 * n:]
    return zab - za - zb + z0


def route_decomposition(model, ids, pa, pb, *, routes=None):
    """Full-vocab interaction carried by each route alone (all other ops linearized).
    By the second-order adjoint identity these sum exactly to the full I."""
    routes = routes or ROUTES
    return {name: mixed_partial(model, ids, pa, pb, nonlinear=groups) for name, groups in routes.items()}
