"""TopK per-layer transcoders (PLT) and cross-layer transcoders (CLT), with the frozen /
soft-frozen / neuron-initialised arms of the Q07 design.

Spaces: a transcoder at layer l reads the MLP input x (post-attention RMSNorm output, the
``mlp.hook_in`` of circuit-tracer) and predicts the MLP output y. Both are rescaled by
per-layer scalars so that E||x/s_in||^2 = E||y/s_out||^2 = d; training happens in the
scaled space and the scales are stored as buffers.

Arms (following Korznikov et al. 2602.14111 §4.1, adapted to transcoders):
  trained          enc iso, dec iso (unit rows), all trainable
  frozen_dec       dec ~ N(0, Sigma_out) then unit-normalised ("cov"), frozen; enc + biases trained
  frozen_dec_iso   same with iso decoder
  frozen_enc       enc iso unit columns, frozen; dec + biases trained ("threshold" = b_enc)
  soft_frozen_dec  dec iso, trainable but projected back to cos >= tau (0.8) with its init
  neuron_init      enc/dec from the SwiGLU neurons (2 features per neuron: g+u / g-u), rest iso
Biases (b_enc, b_dec) are trainable in every arm (the source paper does not say; we choose
and report this). Encoder and decoder are never tied at init.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class ArmSpec:
    name: str
    enc_init: str = "iso"        # iso | cov | neuron
    dec_init: str = "iso"        # iso | cov | neuron
    freeze_enc: bool = False
    freeze_dec: bool = False
    soft_dec_tau: float | None = None
    seed: int = 0

    def to_dict(self):
        return asdict(self)


ARMS = {
    "trained": ArmSpec("trained"),
    "frozen_dec": ArmSpec("frozen_dec", dec_init="cov", freeze_dec=True),
    "frozen_dec_iso": ArmSpec("frozen_dec_iso", dec_init="iso", freeze_dec=True),
    "frozen_enc": ArmSpec("frozen_enc", enc_init="iso", freeze_enc=True),
    "soft_frozen_dec": ArmSpec("soft_frozen_dec", dec_init="iso", soft_dec_tau=0.8),
    "neuron_init": ArmSpec("neuron_init", enc_init="neuron", dec_init="neuron"),
}


def make_arm(name: str, seed: int = 0, **overrides) -> ArmSpec:
    base = ARMS[name]
    d = base.to_dict()
    d.update(overrides)
    d["seed"] = seed
    return ArmSpec(**d)


# ----------------------------------------------------------------------------- init helpers

def _unit(x, dim):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-8)


def _sqrtm_psd(cov):
    evals, evecs = torch.linalg.eigh(cov.double())
    return (evecs * evals.clamp_min(0).sqrt()) @ evecs.T


def sample_dirs(n, d, kind, gen, cov=None):
    """n unit vectors in R^d: ``iso`` uniform on the sphere, ``cov`` ~ N(0, cov) normalised."""
    z = torch.randn(n, d, generator=gen, dtype=torch.float64)
    if kind == "cov":
        if cov is None:
            raise ValueError("cov init needs a covariance")
        z = z @ _sqrtm_psd(cov).T
    elif kind != "iso":
        raise ValueError(kind)
    return _unit(z, -1).float()


def neuron_dirs(W_gate, W_up, W_down, n_features):
    """Neuron-derived (enc [n, d_in], dec [n, d_out]) for the first 2*d_mlp features.
    Feature 2i reads g_i+u_i and writes +W_down[:, i]; feature 2i+1 reads g_i-u_i and writes
    -W_down[:, i] (the two signed halves of a SwiGLU neuron a = silu(g x) * (u x))."""
    g, u = _unit(W_gate.float(), -1), _unit(W_up.float(), -1)
    dn = _unit(W_down.float().T, -1)                      # [d_mlp, d_out]
    enc = torch.stack([_unit(g + u, -1), _unit(g - u, -1)], 1).flatten(0, 1)
    dec = torch.stack([dn, -dn], 1).flatten(0, 1)
    n = min(n_features, enc.shape[0])
    return enc[:n], dec[:n]


@dataclass
class LayerStats:
    """Per-layer statistics from the first activation buffer, used for scaling and init."""
    in_scale: float
    out_scale: float
    out_mean: torch.Tensor          # scaled space, [d]
    out_cov: torch.Tensor | None    # scaled space, [d, d]
    in_cov: torch.Tensor | None = None


def layer_stats(x, y, want_cov=True) -> LayerStats:
    """x, y: [N, d] raw activations for one layer."""
    x, y = x.float(), y.float()
    d = x.shape[-1]
    s_in = (x.pow(2).sum(-1).mean() / d).sqrt().item()
    s_out = (y.pow(2).sum(-1).mean() / d).sqrt().clamp_min(1e-8).item()
    ys = y / s_out
    mu = ys.mean(0)
    cov = None
    in_cov = None
    if want_cov:
        yc = ys - mu
        cov = (yc.T @ yc) / max(1, yc.shape[0] - 1)
        xc = x / s_in
        xc = xc - xc.mean(0)
        in_cov = (xc.T @ xc) / max(1, xc.shape[0] - 1)
    return LayerStats(s_in, s_out, mu, cov, in_cov)


# ----------------------------------------------------------------------------- PLT

class TopKTranscoder(nn.Module):
    """A stack of per-layer TopK transcoders (one per entry of ``layers``), trained jointly
    from the same activation batch. Parameters are stacked over layers for batched matmuls."""

    kind = "plt"

    def __init__(self, layers, d_in, d_out, n_features, k, arm: ArmSpec):
        super().__init__()
        self.layers = list(layers)
        self.L, self.d_in, self.d_out, self.F, self.k = len(self.layers), d_in, d_out, n_features, k
        self.arm = arm
        L, F = self.L, n_features
        self.W_enc = nn.Parameter(torch.zeros(L, d_in, F))
        self.b_enc = nn.Parameter(torch.zeros(L, F))
        self.W_dec = nn.Parameter(torch.zeros(L, F, d_out))
        self.b_dec = nn.Parameter(torch.zeros(L, d_out))
        self.register_buffer("in_scale", torch.ones(L))
        self.register_buffer("out_scale", torch.ones(L))
        if arm.soft_dec_tau is not None:
            self.register_buffer("W_dec_init", torch.zeros(L, F, d_out))
        self.W_enc.requires_grad_(not arm.freeze_enc)
        self.W_dec.requires_grad_(not arm.freeze_dec)

    def config(self):
        return {"kind": self.kind, "layers": self.layers, "d_in": self.d_in, "d_out": self.d_out,
                "n_features": self.F, "k": self.k, "arm": self.arm.to_dict()}

    def layer_index(self, layer):
        return self.layers.index(layer)

    @torch.no_grad()
    def initialize(self, stats: dict, neurons: dict | None = None):
        """stats: layer -> LayerStats; neurons: layer -> (W_gate, W_up, W_down) for neuron init."""
        gen = torch.Generator().manual_seed(1000 + self.arm.seed)
        for i, l in enumerate(self.layers):
            st = stats[l]
            self.in_scale[i] = st.in_scale
            self.out_scale[i] = st.out_scale
            enc = self._dirs(self.arm.enc_init, self.d_in, gen, st.in_cov, neurons, l, "enc")
            dec = self._dirs(self.arm.dec_init, self.d_out, gen, st.out_cov, neurons, l, "dec")
            self.W_enc[i] = enc.T.to(self.W_enc.dtype)
            self.W_dec[i] = dec.to(self.W_dec.dtype)
            self.b_dec[i] = st.out_mean.to(self.b_dec.dtype)
            self.b_enc[i] = 0.0
            if self.arm.soft_dec_tau is not None:
                self.W_dec_init[i] = dec
        return self

    def _dirs(self, kind, d, gen, cov, neurons, layer, which):
        if kind == "neuron":
            enc, dec = neuron_dirs(*neurons[layer], self.F)
            base = enc if which == "enc" else dec
            rest = sample_dirs(self.F - base.shape[0], d, "iso", gen)
            return torch.cat([base, rest], 0)
        return sample_dirs(self.F, d, kind, gen, cov)

    # --- forward (all stacked layers) -----------------------------------------------------
    def encode_pre(self, x, sl=slice(None)):
        """x: [L', N, d_in] raw (for layers[sl]) -> pre-activations [L', N, F]."""
        xs = x / self.in_scale[sl, None, None].to(x.dtype)
        return torch.baddbmm(self.b_enc[sl, None, :].to(xs.dtype), xs, self.W_enc[sl].to(xs.dtype))

    def topk(self, pre):
        vals, idx = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, vals.relu())

    def decode_scaled(self, acts, sl=slice(None)):
        return torch.baddbmm(self.b_dec[sl, None, :].to(acts.dtype), acts, self.W_dec[sl].to(acts.dtype))

    def forward_scaled(self, x, sl=slice(None)):
        pre = self.encode_pre(x, sl)
        acts = self.topk(pre)
        return self.decode_scaled(acts, sl), acts, pre

    def aux_recon(self, aux_acts, sl=slice(None)):
        return torch.bmm(aux_acts, self.W_dec[sl].to(aux_acts.dtype))

    # --- constraints -----------------------------------------------------------------------
    @torch.no_grad()
    def post_step(self):
        if self.arm.freeze_dec:
            return
        W = self.W_dec.data
        if self.arm.soft_dec_tau is not None:
            W.copy_(soft_project(W, self.W_dec_init, self.arm.soft_dec_tau))
        W.copy_(_unit(W, -1))

    def trainable_names(self):
        return [n for n, p in self.named_parameters() if p.requires_grad]


@torch.no_grad()
def soft_project(W, W0, tau):
    """Project each row of W into the cone {w : cos(w, w0) >= tau} around its init w0 (unit)."""
    w0 = _unit(W0.to(W.dtype), -1)
    wn = _unit(W, -1)
    cos = (wn * w0).sum(-1, keepdim=True)
    perp = _unit(wn - cos * w0, -1)
    proj = tau * w0 + math.sqrt(1 - tau * tau) * perp
    return torch.where(cos < tau, proj * W.norm(dim=-1, keepdim=True), W)


# ----------------------------------------------------------------------------- CLT

class CrossLayerTranscoder(nn.Module):
    """TopK cross-layer transcoder over contiguous layers ``layers``: features at source
    layer s read the MLP input at s and write to the MLP outputs of every layer t >= s.
    W_dec[s] has shape [F, L - s, d] (target-major after the feature axis). TopK is applied per
    source layer (k per layer). The concatenated decoder of each feature is unit-norm for
    trainable arms."""

    kind = "clt"

    def __init__(self, layers, d_in, d_out, n_features, k, arm: ArmSpec):
        super().__init__()
        self.layers = list(layers)
        if self.layers != list(range(self.layers[0], self.layers[0] + len(self.layers))):
            raise ValueError("CLT layers must be contiguous")
        self.L, self.d_in, self.d_out, self.F, self.k = len(self.layers), d_in, d_out, n_features, k
        self.arm = arm
        L, F = self.L, n_features
        self.W_enc = nn.Parameter(torch.zeros(L, d_in, F))
        self.b_enc = nn.Parameter(torch.zeros(L, F))
        self.W_dec = nn.ParameterList([nn.Parameter(torch.zeros(F, L - s, d_out)) for s in range(L)])
        self.b_dec = nn.Parameter(torch.zeros(L, d_out))
        self.register_buffer("in_scale", torch.ones(L))
        self.register_buffer("out_scale", torch.ones(L))
        if arm.soft_dec_tau is not None:
            for s in range(L):
                self.register_buffer(f"W_dec_init_{s}", torch.zeros(F, L - s, d_out))
        self.W_enc.requires_grad_(not arm.freeze_enc)
        for p in self.W_dec:
            p.requires_grad_(not arm.freeze_dec)

    config = TopKTranscoder.config
    layer_index = TopKTranscoder.layer_index
    trainable_names = TopKTranscoder.trainable_names
    topk = TopKTranscoder.topk
    encode_pre = TopKTranscoder.encode_pre

    @torch.no_grad()
    def initialize(self, stats: dict, neurons: dict | None = None):
        if "neuron" in (self.arm.enc_init, self.arm.dec_init):
            raise NotImplementedError("neuron init is PLT-only")
        gen = torch.Generator().manual_seed(2000 + self.arm.seed)
        for s, l in enumerate(self.layers):
            st = stats[l]
            self.in_scale[s] = st.in_scale
            self.out_scale[s] = st.out_scale
            self.W_enc[s] = sample_dirs(self.F, self.d_in, self.arm.enc_init, gen, st.in_cov).T
            self.b_dec[s] = st.out_mean
            blocks = [sample_dirs(self.F, self.d_out, self.arm.dec_init, gen, stats[self.layers[t]].out_cov)
                      for t in range(s, self.L)]
            dec = _unit(torch.stack(blocks, 1).flatten(1), -1).view(self.F, self.L - s, self.d_out)
            self.W_dec[s].copy_(dec)
            if self.arm.soft_dec_tau is not None:
                getattr(self, f"W_dec_init_{s}").copy_(dec)
        return self

    def decode_scaled(self, acts, sl=slice(None)):
        """acts: [L, N, F] (all source layers) -> [L, N, d] scaled outputs."""
        L, N, _ = acts.shape
        out = self.b_dec[:, None, :].to(acts.dtype).expand(L, N, self.d_out).clone()
        for s in range(L):
            c = (acts[s] @ self.W_dec[s].to(acts.dtype).view(self.F, -1)).view(N, L - s, self.d_out)
            out[s:] += c.transpose(0, 1)
        return out

    def forward_scaled(self, x, sl=slice(None)):
        pre = self.encode_pre(x)
        acts = self.topk(pre)
        return self.decode_scaled(acts), acts, pre

    def aux_recon(self, aux_acts, sl=slice(None)):
        """Own-layer block only (cheap AuxK for CLTs)."""
        return torch.stack([aux_acts[s] @ self.W_dec[s][:, 0].to(aux_acts.dtype) for s in range(self.L)])

    @torch.no_grad()
    def post_step(self):
        if self.arm.freeze_dec:
            return
        for s in range(self.L):
            W = self.W_dec[s].data
            flat = W.view(self.F, -1)
            if self.arm.soft_dec_tau is not None:
                W0 = getattr(self, f"W_dec_init_{s}").view(self.F, -1)
                flat.copy_(soft_project(flat, W0, self.arm.soft_dec_tau))
            flat.copy_(_unit(flat, -1))


def build_module(kind, layers, d_in, d_out, n_features, k, arm):
    cls = {"plt": TopKTranscoder, "clt": CrossLayerTranscoder}[kind]
    return cls(layers, d_in, d_out, n_features, k, arm)


def load_module(path, map_location="cpu"):
    ck = torch.load(path, map_location=map_location, weights_only=False)
    cfg = ck["config"]
    arm = ArmSpec(**cfg["arm"])
    m = build_module(cfg["kind"], cfg["layers"], cfg["d_in"], cfg["d_out"], cfg["n_features"], cfg["k"], arm)
    m.load_state_dict(ck["state"])
    return m
