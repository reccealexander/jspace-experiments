"""A common interface over every replacement arm, used by fidelity, attribution and
faithfulness code. All tensors are in the model's raw spaces.

  features(l, x)        -> acts [..., F]  (dense; zeros off the active set)
  decode_to(l, acts)    -> MLP-output reconstruction at layer l from {layer: acts} (CLT: all
                           source layers <= l; PLT/neurons: layer l only)
  enc_vectors(l, idx, x_pos) -> [n, d]: the linear read vector of each target node, so that
                           pre-activation = enc . x + enc_bias (neurons: s_i * W_up[i] with the
                           SwiGLU gate s_i = silu(gate_i . x) frozen at x_pos)
  enc_bias(l, idx)      -> [n]
  dec_vectors(l, idx)   -> {target_layer: [n, d]} write vectors (activation-scaled edges)
  dec_bias(l)           -> [d] constant part of the reconstruction at layer l (or None)
"""

from __future__ import annotations

import glob
import os

import torch

from q07.model import mlp_hidden


class Replacement:
    name = "base"
    cross_layer = False
    layers: list

    def covers(self, l):
        return l in self._layer_set


class TranscoderReplacement(Replacement):
    def __init__(self, mod, name=None):
        self.mod = mod.eval()
        for p in self.mod.parameters():
            p.requires_grad_(False)
        self.name = name or mod.arm.name
        self.layers = list(mod.layers)
        self._layer_set = set(self.layers)
        self.cross_layer = mod.kind == "clt"
        self.width = mod.F

    def _i(self, l):
        return self.layers.index(l)

    def features(self, l, x):
        m, i = self.mod, self._i(l)
        pre = (x.float() / m.in_scale[i]) @ m.W_enc[i].float() + m.b_enc[i].float()
        vals, idx = pre.topk(m.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, vals.relu())

    def decode_to(self, l, acts):
        m, j = self.mod, self._i(l)
        if not self.cross_layer:
            return ((acts[l] @ m.W_dec[j].float()) + m.b_dec[j].float()) * m.out_scale[j]
        out = m.b_dec[j].float()
        for s in range(j + 1):
            a = acts.get(self.layers[s])
            if a is not None:
                out = out + a @ m.W_dec[s][:, j - s].float()
        return out * m.out_scale[j]

    def dec_bias(self, l):
        m, j = self.mod, self._i(l)
        return m.b_dec[j].float() * m.out_scale[j]

    def enc_vectors(self, l, idx, x_pos=None):
        m, i = self.mod, self._i(l)
        return (m.W_enc[i][:, idx].float() / m.in_scale[i]).T

    def enc_bias(self, l, idx):
        return self.mod.b_enc[self._i(l)][idx].float()

    def dec_vectors(self, l, idx):
        m, s = self.mod, self._i(l)
        if not self.cross_layer:
            return {l: m.W_dec[s][idx].float() * m.out_scale[s]}
        return {self.layers[s + t]: m.W_dec[s][idx, t].float() * m.out_scale[s + t]
                for t in range(m.L - s)}


class NeuronReplacement(Replacement):
    """Sparsified MLP: keep the top-k SwiGLU hidden units by |a| at each position (k=None:
    all units, i.e. the exact MLP)."""

    def __init__(self, model, k, layers=None, name=None):
        self.model = model
        self.blocks = model.model.layers
        self.k = k
        self.layers = list(range(model.config.num_hidden_layers)) if layers is None else list(layers)
        self._layer_set = set(self.layers)
        self.name = name or (f"neuron_k{k}" if k is not None else "neuron_all")
        self.width = model.config.intermediate_size

    def features(self, l, x):
        a, _ = mlp_hidden(self.blocks[l], x.to(self.blocks[l].mlp.up_proj.weight.dtype))
        a = a.float()
        if self.k is None or self.k >= a.shape[-1]:
            return a
        idx = a.abs().topk(self.k, dim=-1).indices
        return torch.zeros_like(a).scatter_(-1, idx, a.gather(-1, idx))

    def decode_to(self, l, acts):
        return acts[l] @ self.blocks[l].mlp.down_proj.weight.float().T

    def dec_bias(self, l):
        return None

    def enc_vectors(self, l, idx, x_pos=None):
        """x_pos: [n, d], the MLP input at each target node's position."""
        mlp = self.blocks[l].mlp
        g = (x_pos.float() * mlp.gate_proj.weight[idx].float()).sum(-1)
        s = mlp.act_fn(g)
        return s[:, None] * mlp.up_proj.weight[idx].float()

    def enc_bias(self, l, idx):
        return torch.zeros(len(idx), device=self.blocks[l].mlp.up_proj.weight.device)

    def dec_vectors(self, l, idx):
        return {l: self.blocks[l].mlp.down_proj.weight[:, idx].float().T}


class ExternalPLTReplacement(Replacement):
    """Pretrained per-layer transcoders in circuit-tracer format (``layer_{i}.safetensors``
    with W_enc [F,d], W_dec [F,d], b_enc [F], b_dec [d]; optional ``activation_function.threshold``
    (JumpReLU), optional ``W_skip`` [d,d]; else ReLU). Used for mwhanna/qwen3-*-transcoders*.
    Weights stay in their stored dtype; matmuls are in that dtype, outputs in fp32."""

    def __init__(self, path, layers=None, device="cuda", name="hanna_plt", model=None, input_mode="mlp_in"):
        """input_mode: ``mlp_in`` (HF post-attention RMSNorm output, gain included) or
        ``no_gain`` (x / ln2.weight: TransformerLens ``ln2.hook_normalized`` with folded gains).
        ``auto`` is resolved by ``choose_input_mode`` on real activations."""
        from safetensors.torch import load_file
        files = sorted(glob.glob(os.path.join(path, "layer_*.safetensors")),
                       key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))
        if not files:
            raise FileNotFoundError(f"no layer_*.safetensors under {path}")
        self.p = {}
        for f in files:
            l = int(f.rsplit("_", 1)[1].split(".")[0])
            if layers is not None and l not in layers:
                continue
            self.p[l] = {k: v.to(device) for k, v in load_file(f).items()}
        self.layers = sorted(self.p)
        self._layer_set = set(self.layers)
        self.name = name
        self.width = self.p[self.layers[0]]["W_enc"].shape[0]
        self.input_mode = input_mode
        self.gain = {}
        if model is not None:
            for l in self.layers:
                self.gain[l] = model.model.layers[l].post_attention_layernorm.weight.detach().float().to(device)

    def _x(self, l, x):
        if self.input_mode == "no_gain":
            return x.float() / self.gain[l]
        return x

    def features(self, l, x):
        p = self.p[l]
        x = self._x(l, x)
        pre = (x.to(p["W_enc"].dtype) @ p["W_enc"].T).float() + p["b_enc"].float()
        thr = p.get("activation_function.threshold")
        if thr is not None:
            return pre * (pre > thr.float())
        return pre.relu()

    def decode_to(self, l, acts):
        p = self.p[l]
        return (acts[l].to(p["W_dec"].dtype) @ p["W_dec"]).float() + p["b_dec"].float()

    def dec_bias(self, l):
        return self.p[l]["b_dec"].float()

    def enc_vectors(self, l, idx, x_pos=None):
        v = self.p[l]["W_enc"][idx].float()
        return v / self.gain[l] if self.input_mode == "no_gain" else v

    def enc_bias(self, l, idx):
        return self.p[l]["b_enc"][idx].float()

    def dec_vectors(self, l, idx):
        return {l: self.p[l]["W_dec"][idx].float()}


@torch.no_grad()
def choose_input_mode(R: "ExternalPLTReplacement", mlp_in: dict, mlp_out: dict, layers=None):
    """Pick the input convention with the lower mean FVU on the given activations."""
    layers = layers or R.layers[:: max(1, len(R.layers) // 4)]
    fvu = {}
    for mode in ("mlp_in", "no_gain"):
        R.input_mode = mode
        v = []
        for l in layers:
            y = mlp_out[l][:, 1:].float()
            yh = R.decode_to(l, {l: R.features(l, mlp_in[l])})[:, 1:]
            v.append(((y - yh).pow(2).sum() / (y - y.mean((0, 1))).pow(2).sum()).item())
        fvu[mode] = sum(v) / len(v)
    R.input_mode = min(fvu, key=fvu.get)
    return fvu


def spliced_mlp_fn(R: Replacement, *, errors=None, mask_fn=None, only=None, freeze_pos0=None, state=None):
    """An ``mlp_fn`` for Replay.run that replaces MLPs with R's reconstruction.

    errors: {layer: [B or 1, T, d]} added to the reconstruction (local-replacement error nodes)
    mask_fn(l, acts) -> acts: interventions on feature activations
    only: replace only this set of layers (others run the real MLP)
    freeze_pos0: {layer: [B or 1, d]} real MLP output at position 0 (the attention sink, treated
                 as an input node: no features there)
    """
    st = {} if state is None else state

    def fn(l, x):
        if not R.covers(l) or (only is not None and l not in only):
            return None
        a = R.features(l, x)
        if freeze_pos0 is not None:
            a = a.clone()
            a[:, 0] = 0
        if mask_fn is not None:
            a = mask_fn(l, a)
        if not R.cross_layer:  # only CLTs need earlier layers' activations; dense acts are big
            st.clear()
        st[l] = a
        y = R.decode_to(l, st)
        if errors is not None:
            y = y + errors[l]
        if freeze_pos0 is not None:
            y = y.clone()
            y[:, 0] = freeze_pos0[l]
        return y.to(x.dtype)

    return fn
