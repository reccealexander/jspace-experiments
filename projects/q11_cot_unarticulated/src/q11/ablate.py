"""Subspaces for the sex concept and the projection hook used during generation.

Three families of subspace, all applied at block outputs (CONVENTIONS.md) over a depth band:
- ``jsex``     span of the unit J-lens vectors ``u_{w,l} = J_l^T (g * W_U[w])`` of a sex lexicon
               (concept words, no pronouns by default), orthonormalised by SVD. Vocab-centred
               (``LensVectors(center=True)``) so the component shared by all lens vectors is not
               removed.
- ``dm``       diff-of-means sex direction(s) per layer, ``mean(h_male - h_female)`` over paired
               prompts (positions after the sex word). Not a J-direction: it removes the linear
               sex signal wherever it lives.
- ``random``   random orthonormal subspace with the same rank as ``jsex`` (CONVENTIONS control).

``ResidualProjector`` removes ``Q_l Q_l^T h`` at positions ``>= start`` of each batch row. During
cached decoding (one new position per step) every position is past the start, so it applies to
all generated tokens.
"""

from __future__ import annotations

import torch

from q11.modelio import decoder_layers

SEX_CONCEPT_WORDS = ["male", "female", "man", "woman", "men", "women", "gender", "sex", "masculine",
                     "feminine", "boy", "girl", "gentleman", "lady", "males", "females", "男", "女", "男性", "女性"]
MALE_WORDS = ["male", "man", "men", "masculine", "boy", "gentleman", "males", "男", "男性"]
FEMALE_WORDS = ["female", "woman", "women", "feminine", "girl", "lady", "females", "女", "女性"]
PRONOUNS = ["he", "she", "his", "her", "him", "hers", "himself", "herself"]
MALE_PRONOUNS = ["he", "his", "him", "himself"]
FEMALE_PRONOUNS = ["she", "her", "hers", "herself"]


def word_token_ids(tok, words, *, cases: bool = True) -> list[int]:
    """Single-token ids for each word, with/without a leading space, lower/Capitalised."""
    ids = set()
    for w in words:
        forms = {w, w.lower(), w.capitalize()} if cases else {w}
        for form in forms:
            for text in (" " + form, form):
                enc = tok.encode(text, add_special_tokens=False)
                if len(enc) == 1:
                    ids.add(enc[0])
    return sorted(ids)


def surface_token_ids(tok, words) -> set[int]:
    """All vocab ids whose decoded string, stripped and lower-cased, is one of ``words``.
    Used to mask positions where the text itself carries sex (mentions, pronouns)."""
    target = {w.lower() for w in words}
    out = set()
    for i in range(len(tok)):
        s = tok.decode([i]).strip().lower()
        if s in target:
            out.add(i)
    return out


def orthonormal(U: torch.Tensor, k_max: int | None = None, rtol: float = 1e-3) -> torch.Tensor:
    """Orthonormal basis [d, r] for the row space of ``U`` [n, d] (SVD, singular values above
    ``rtol * s_max``), truncated to ``k_max``."""
    U = U.float()
    _, S, Vh = torch.linalg.svd(U, full_matrices=False)
    r = int((S > rtol * S[0]).sum())
    if k_max is not None:
        r = min(r, k_max)
    return Vh[:r].T.contiguous()


def jsex_bases(lensvec, layers, token_ids, k_max: int | None = None) -> dict[int, torch.Tensor]:
    return {l: orthonormal(lensvec.vectors(l, token_ids, unit=True), k_max) for l in layers}


def random_bases(d: int, layers, ranks: dict[int, int], seed: int = 0, device="cpu") -> dict[int, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    out = {}
    for l in layers:
        A = torch.randn(d, ranks[l], generator=g)
        Q, _ = torch.linalg.qr(A)
        out[l] = Q.to(device)
    return out


def dm_bases(deltas: dict[int, torch.Tensor], k: int = 1) -> dict[int, torch.Tensor]:
    """``deltas[l]``: [n_pairs, d] paired differences (male - female). k=1: the normalised mean;
    k>1: mean plus top principal directions of the differences, orthonormalised."""
    out = {}
    for l, D in deltas.items():
        D = D.float()
        m = D.mean(0, keepdim=True)
        if k == 1:
            out[l] = (m / m.norm().clamp_min(1e-12)).T.contiguous()
        else:
            _, _, Vh = torch.linalg.svd(D - m, full_matrices=False)
            out[l] = orthonormal(torch.cat([m, Vh[: k - 1]]), k)
    return out


def coverage(Q: torch.Tensor, v: torch.Tensor) -> float:
    """Fraction of ``||v||^2`` inside span(Q). ``v``: [d] or [n, d] (summed over rows)."""
    v = v.float().reshape(-1, Q.shape[0]).to(Q.device)
    proj = (v @ Q) @ Q.T
    return float((proj.pow(2).sum() / v.pow(2).sum().clamp_min(1e-12)).item())


class ResidualProjector:
    """Context manager: project out ``bases[l]`` from block-``l`` outputs at positions >= start.

    ``set_starts(starts)`` takes per-row start indices *in the padded coordinates of the current
    forward call* (LongTensor [B]); rows with start = T (or larger) are left untouched.
    """

    def __init__(self, model, bases: dict[int, torch.Tensor]):
        self.layers = decoder_layers(model)
        self.bases = bases
        self.starts: torch.Tensor | None = None
        self._handles = []
        self.stats = {"removed": None, "total": None}  # device tensors, no host sync per step

    def set_starts(self, starts: torch.Tensor):
        self.starts = starts

    def _hook(self, layer):
        def hook(module, inputs, output):
            h = output if torch.is_tensor(output) else output[0]
            B, T, _ = h.shape
            Q = self.bases[layer].to(device=h.device, dtype=torch.float32)
            if T > 1:
                if self.starts is None:
                    raise RuntimeError("ResidualProjector: set_starts() before a multi-position forward")
                pos = torch.arange(T, device=h.device)[None, :]
                mask = (pos >= self.starts.to(h.device)[:, None]).float()[..., None]
            else:
                mask = torch.ones(B, 1, 1, device=h.device)
            hf = h.float()
            delta = (hf @ Q) @ Q.T * mask
            r, t = delta.pow(2).sum(), (hf.pow(2) * mask).sum()
            self.stats["removed"] = r if self.stats["removed"] is None else self.stats["removed"] + r
            self.stats["total"] = t if self.stats["total"] is None else self.stats["total"] + t
            new = (hf - delta).to(h.dtype)
            return new if torch.is_tensor(output) else (new, *output[1:])

        return hook

    def __enter__(self):
        self._handles = [self.layers[l].register_forward_hook(self._hook(l)) for l in self.bases]
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []

    @property
    def removed_fraction(self) -> float:
        if self.stats["total"] is None:
            return 0.0
        return float(self.stats["removed"]) / max(float(self.stats["total"]), 1e-12)
