"""J-lens readout geometry and the J / non-J decompositions.

Two definitions of "the J-space part" of a vector ``x`` at layer ``l`` (both reported):

* ``sparse`` (the paper's, 2607.15495 §3.1): non-negative OMP of ``x`` onto the unit
  J-lens dictionary with ``k`` atoms (k=16 there); the J part is the orthogonal
  projection of ``x`` onto the span of the chosen atoms (the paper's ``d_F``), the
  non-J part is the remainder. Support is concept-specific.
* ``subspace`` (Viswanath, LessWrong 2026): the top-``r`` right singular directions of
  the readout map ``M_l = W_c J_l`` (``W_c`` = vocabulary-centred ``g * W_U``), i.e. the
  residual directions that change the J-lens readout most. ``r`` is chosen by a rule
  fixed before any report is seen (participation ratio of the spectrum by default);
  a rank sweep is a separate job.

Centring ``W`` removes the vocabulary-mean row, which only shifts every logit by the
same constant (softmax-invariant), so it does not change any lens ranking; it stops
the shared component of all lens vectors from occupying the top singular direction.
"""

from __future__ import annotations

import hashlib

import torch

import jspace

from . import modelio


def _seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)


@torch.no_grad()
def norm_gain(hf) -> torch.Tensor:
    norm = modelio.decoder(hf).norm
    p = next(norm.parameters())
    ones = torch.ones(1, modelio.d_model(hf), device=p.device, dtype=p.dtype)
    return norm(ones).float()[0]


class LensGeom:
    """Lens matrices + effective unembedding on one device, with per-layer caches."""

    def __init__(self, hf, lens, *, device=None, center: bool = True, layers=None):
        self.device = device or modelio.device_of(hf)
        W = modelio.lm_head(hf).weight.float().to(self.device) * norm_gain(hf).to(self.device)[None]
        self.W = W - W.mean(0, keepdim=True) if center else W
        keep = lens.source_layers if layers is None else [l for l in layers if l in lens.jacobians]
        self.J = {l: lens.jacobians[l].float().to(self.device) for l in keep}
        self.d = self.W.shape[1]
        self._wtw = None
        self._eig: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._dict: tuple[int, torch.Tensor] | None = None

    # ---------------- readout spectrum / subspace ----------------
    def wtw(self) -> torch.Tensor:
        if self._wtw is None:
            G = torch.zeros(self.d, self.d, device=self.device)
            for s in range(0, self.W.shape[0], 16384):
                w = self.W[s:s + 16384]
                G += w.T @ w
            self._wtw = G
        return self._wtw

    def eig(self, l: int):
        """Eigen-decomposition of ``M_l^T M_l`` (descending): (eigvals [d], eigvecs [d, d])."""
        if l not in self._eig:
            J = self.J[l]
            G = J.T @ self.wtw() @ J
            G = (G + G.T) / 2
            vals, vecs = torch.linalg.eigh(G.double())
            self._eig[l] = (vals.flip(0).clamp_min(0).float(), vecs.flip(1).float())
        return self._eig[l]

    def rank_for(self, l: int, rule) -> int:
        vals, _ = self.eig(l)
        if isinstance(rule, int) and not isinstance(rule, bool):
            return max(1, min(rule, self.d - 1))
        if isinstance(rule, float):
            return max(1, min(round(rule * self.d), self.d - 1))
        if rule == "pr":  # participation ratio of the readout spectrum
            return max(1, min(round(float(vals.sum() ** 2 / (vals ** 2).sum())), self.d - 1))
        if isinstance(rule, str) and rule.startswith("e"):  # e90: 90% of ||M||_F^2
            q = float(rule[1:]) / 100
            c = torch.cumsum(vals, 0) / vals.sum()
            return max(1, min(int((c < q).sum()) + 1, self.d - 1))
        raise ValueError(f"unknown rank rule {rule!r}")

    def basis(self, l: int, r: int) -> torch.Tensor:
        return self.eig(l)[1][:, :r]  # [d, r], orthonormal

    # ---------------- dictionary / readout ----------------
    def dictionary(self, l: int) -> torch.Tensor:
        """Unit J-lens vectors [vocab, d] at layer l (one layer cached)."""
        if self._dict is None or self._dict[0] != l:
            self._dict = None
            U = self.W @ self.J[l]
            U = U / U.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            self._dict = (l, U)
        return self._dict[1]

    def lens_vectors(self, l: int, token_ids) -> torch.Tensor:
        ids = torch.as_tensor(token_ids, device=self.device)
        U = self.W[ids] @ self.J[l]
        return U / U.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def scores(self, l: int, h: torch.Tensor) -> torch.Tensor:
        """J-lens scores [..., vocab]; same ranking as the lens readout."""
        return (h.float().to(self.device) @ self.J[l].T) @ self.W.T


# --------------------------------------------------------------------------- #
# decompositions
# --------------------------------------------------------------------------- #


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _span_project(x: torch.Tensor, atoms: torch.Tensor) -> torch.Tensor:
    """Project rows x [n, d] onto span of per-row atoms [n, k, d]."""
    Q, _ = torch.linalg.qr(atoms.transpose(-1, -2))  # [n, d, k]
    return torch.einsum("ndk,nk->nd", Q, torch.einsum("ndk,nd->nk", Q, x))


def decompose(geom: LensGeom, l: int, x: torch.Tensor, spec: dict, *, rank: int | None = None):
    """J part of rows ``x`` [n, d] under ``spec`` ({"kind": "sparse", "k": 16} or
    {"kind": "subspace", "rank": rule}). Returns (J_part [n, d], info dict)."""
    x = x.float().to(geom.device)
    if spec["kind"] == "subspace":
        r = rank if rank is not None else geom.rank_for(l, spec["rank"])
        V = geom.basis(l, r)
        return (x @ V) @ V.T, {"rank": r}
    if spec["kind"] == "sparse":
        D = geom.dictionary(l)
        dec = jspace.nn_omp(x, D, spec["k"])
        supp = dec.support.clamp_min(0)
        atoms = D[supp] * (dec.support >= 0)[..., None]
        return _span_project(x, atoms), {"support": dec.support, "coef": dec.coef}
    raise ValueError(spec["kind"])


def components(geom: LensGeom, l: int, x: torch.Tensor, names: list[str], defs: dict[str, dict],
               *, ranks: dict[str, int] | None = None) -> tuple[dict, dict]:
    """Unit-norm injection directions for concept vectors ``x`` [n, d] at layer ``l``.

    Returns ({key: [n, d]}, {def: frac_J [n]}) with keys ``"full"`` and
    ``f"{def}/{comp}"`` for comp in J, nonJ, randJ, randNonJ. Random controls are
    seeded by the concept name and shared across layers (one Gaussian draw / one atom
    set per concept), so they are as layer-coherent as the concept components.
    """
    x = x.float().to(geom.device)
    n, d = x.shape
    out = {"full": _unit(x)}
    fracs = {}
    z = torch.stack([torch.randn(d, generator=torch.Generator().manual_seed(_seed("z:" + nm)))
                     for nm in names]).to(geom.device)
    for dname, spec in defs.items():
        rk = None if ranks is None else ranks.get(dname)
        J, info = decompose(geom, l, x, spec, rank=rk)
        out[f"{dname}/J"] = _unit(J)
        out[f"{dname}/nonJ"] = _unit(x - J)
        fracs[dname] = ((J.norm(dim=-1) / x.norm(dim=-1)) ** 2).cpu()
        if spec["kind"] == "subspace":
            V = geom.basis(l, info["rank"])
            zJ = (z @ V) @ V.T
            out[f"{dname}/randJ"] = _unit(zJ)
            out[f"{dname}/randNonJ"] = _unit(z - zJ)
        else:
            D = geom.dictionary(l)
            k = spec["k"]
            rj = []
            for i, nm in enumerate(names):
                g = torch.Generator().manual_seed(_seed("atoms:" + nm))
                ids = torch.randint(0, D.shape[0], (k,), generator=g).to(geom.device)
                c = info["coef"][i].abs().sort(descending=True).values
                c = torch.where(c > 0, c, torch.full_like(c, c[c > 0].min() if (c > 0).any() else 1.0))
                rj.append(c @ D[ids])
            out[f"{dname}/randJ"] = _unit(torch.stack(rj))
            zJ, _ = decompose(geom, l, z, spec)
            out[f"{dname}/randNonJ"] = _unit(z - zJ)
    return out, fracs


# --------------------------------------------------------------------------- #
# slot metrics
# --------------------------------------------------------------------------- #


def energy_fraction(delta: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """||V^T delta||^2 / ||delta||^2 per row (V orthonormal [d, r])."""
    delta = delta.float().to(V.device)
    return ((delta @ V).norm(dim=-1) ** 2 / (delta.norm(dim=-1) ** 2).clamp_min(1e-12)).cpu()


def token_rank(scores: torch.Tensor, ids_per_row: list[list[int]]) -> torch.Tensor:
    """1-based rank of the best of each row's token ids in ``scores`` [B, vocab]."""
    out = []
    for b, ids in enumerate(ids_per_row):
        best = scores[b, ids].max()
        out.append(int((scores[b] > best).sum()) + 1)
    return torch.tensor(out)
