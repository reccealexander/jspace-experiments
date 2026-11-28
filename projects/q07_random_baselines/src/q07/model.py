"""Model loading, tiny test models, weight randomisation, and a replay forward.

The replay forward re-implements the Qwen3 decoder from the HF submodules so we control
exactly what is frozen. With ``frozen=`` constants from a clean run (RMSNorm scales and
attention probabilities), the residual stream is a *linear* function of the embedding and
the MLP outputs, which is what the local replacement model of attribution graphs needs.
Without ``frozen=`` it reproduces the HF forward (tested in tests/test_model.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import transformers
from transformers.models.qwen3 import modeling_qwen3 as mq


# ----------------------------------------------------------------------------- loading

def load_model(name: str, *, dtype=torch.bfloat16, device="cuda", attn="sdpa"):
    """Load a Qwen3 causal LM. ``device_map`` placement (never ``.cuda()``: it briefly
    doubles memory). Parameters get ``requires_grad=False``."""
    model = transformers.AutoModelForCausalLM.from_pretrained(
        name, dtype=dtype, device_map=device, attn_implementation=attn
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def tiny_qwen3(*, n_layers=2, d_model=64, n_heads=4, n_kv=2, head_dim=16, d_mlp=128,
               vocab=256, seed=0, init_std=0.08, dtype=torch.float32):
    """A tiny random-init Qwen3ForCausalLM for CPU tests (eager attention)."""
    cfg = transformers.Qwen3Config(
        vocab_size=vocab, hidden_size=d_model, intermediate_size=d_mlp,
        num_hidden_layers=n_layers, num_attention_heads=n_heads, num_key_value_heads=n_kv,
        head_dim=head_dim, max_position_embeddings=512, tie_word_embeddings=True,
        initializer_range=init_std, rms_norm_eps=1e-6,
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(seed)
    model = transformers.Qwen3ForCausalLM(cfg).to(dtype)
    randomize_model(model, mode="reinit", seed=seed, scope="all", std=init_std)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ----------------------------------------------------------------------------- randomisation

def _is_norm(name: str) -> bool:
    return name.endswith("norm.weight")


@torch.no_grad()
def randomize_model(model, *, mode: str, seed: int, scope: str = "blocks", std: float | None = None,
                    check: bool = True) -> dict:
    """Randomise a loaded model in place, for the J-lens random-model controls.

    mode:
      - ``reinit``:  Linear/embedding weights ~ N(0, std) (std = config.initializer_range),
                     RMSNorm gains = 1. This is done by hand: in transformers v5,
                     ``_init_weights`` is a no-op on loaded checkpoints, so calling it would
                     leave the trained weights in place and the control would falsely pass.
      - ``shuffle``: permute the entries of every parameter tensor independently (keeps each
                     tensor's value multiset, destroys structure).
    scope: ``blocks`` (decoder layers only; embedding, final norm and tied unembedding kept)
           or ``all``.
    Generation is on CPU with a seeded generator, so the result is device-independent.
    Returns per-tensor stats; with ``check`` asserts that every non-constant tensor changed.
    """
    if mode not in ("reinit", "shuffle"):
        raise ValueError(mode)
    std = model.config.initializer_range if std is None else std
    gen = torch.Generator().manual_seed(seed)
    stats = {}
    params = [(n, p) for n, p in model.named_parameters()]
    if scope == "blocks":
        params = [(n, p) for n, p in params if ".layers." in n]
    elif scope != "all":
        raise ValueError(scope)
    seen = set()
    for name, p in params:
        if p.data_ptr() in seen:  # tied weights
            continue
        seen.add(p.data_ptr())
        old = p.detach().float().cpu().clone() if check else None
        if mode == "reinit":
            new = torch.ones(p.shape) if _is_norm(name) else torch.randn(p.shape, generator=gen) * std
        else:
            flat = p.detach().float().cpu().flatten()
            new = flat[torch.randperm(flat.numel(), generator=gen)].view(p.shape)
        p.copy_(new.to(p.dtype))
        if check:
            constant = bool((old == old.flatten()[0]).all())
            frac_same = (p.detach().float().cpu() == old).float().mean().item()
            stats[name] = {"frac_unchanged": frac_same, "constant_before": constant}
            if not constant and not (mode == "reinit" and _is_norm(name)):
                assert frac_same < 0.5, f"randomize_model: {name} did not change ({frac_same:.2f} unchanged)"
    return stats


# ----------------------------------------------------------------------------- replay

@dataclass
class ReplayOut:
    mlp_in: dict = field(default_factory=dict)    # layer -> [B, T, d] post-attention-norm MLP input
    mlp_out: dict = field(default_factory=dict)   # layer -> [B, T, d]
    resid: dict = field(default_factory=dict)     # layer -> [B, T, d] block output
    final_normed: torch.Tensor | None = None      # [B, T, d] or [B, d] (last position)
    logits: torch.Tensor | None = None
    frozen: dict | None = None


class Replay:
    """Functional Qwen3 forward over an HF ``Qwen3ForCausalLM``'s modules."""

    def __init__(self, hf_model):
        m = hf_model.model
        cfg = hf_model.config
        if getattr(cfg, "use_sliding_window", False) and getattr(cfg, "sliding_window", None):
            raise NotImplementedError("sliding-window attention")
        self.hf = hf_model
        self.embed = m.embed_tokens
        self.layers = m.layers
        self.norm = m.norm
        self.rotary = m.rotary_emb
        self.lm_head = hf_model.lm_head
        self.n_layers = cfg.num_hidden_layers
        self.d_model = cfg.hidden_size
        self.d_mlp = cfg.intermediate_size

    @property
    def device(self):
        return self.embed.weight.device

    @property
    def dtype(self):
        return self.embed.weight.dtype

    @staticmethod
    def _rms(mod, x, key, frozen, rec):
        xf = x.float()
        if frozen is not None:
            s = frozen[key]
        else:
            s = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + mod.variance_epsilon)
        if rec is not None:
            rec[key] = s.detach()
        return mod.weight * (xf * s).to(x.dtype)

    def _attn(self, l, x, cos, sin, frozen, rec):
        attn = self.layers[l].self_attn
        B, T, _ = x.shape
        hd = attn.head_dim
        v = attn.v_proj(x).view(B, T, -1, hd).transpose(1, 2)
        key = ("attn", l)
        if frozen is not None:
            probs = frozen[key]
        else:
            q = attn.q_norm(attn.q_proj(x).view(B, T, -1, hd)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(x).view(B, T, -1, hd)).transpose(1, 2)
            q, k = mq.apply_rotary_pos_emb(q, k, cos, sin)
            k = mq.repeat_kv(k, attn.num_key_value_groups)
            scores = torch.matmul(q, k.transpose(2, 3)) * attn.scaling
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
            scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
            probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(x.dtype)
        if rec is not None:
            rec[key] = probs.detach()
        vr = mq.repeat_kv(v, attn.num_key_value_groups)
        out = torch.matmul(probs.to(vr.dtype), vr).transpose(1, 2).reshape(B, T, -1)
        return attn.o_proj(out)

    def run(self, input_ids=None, *, embeds=None, mlp_fn=None, frozen=None, record_frozen=False,
            final="logits", capture=("mlp_in", "mlp_out"), stop_after=None) -> ReplayOut:
        """Run the decoder.

        mlp_fn(layer, x_norm) -> mlp output or None (None = the real MLP).
        frozen: constants from a ``record_frozen=True`` run; they broadcast over batch.
        final: ``logits`` (all positions), ``last`` (normed last-position residual and its
               logits), ``last_normed`` (normed last-position residual only), ``none``.
        stop_after: stop after this layer (no final norm).
        """
        out = ReplayOut()
        rec = {} if record_frozen else None
        h = self.embed(input_ids) if embeds is None else embeds
        B, T, _ = h.shape
        pos = torch.arange(T, device=h.device)[None]
        cos, sin = self.rotary(h, pos)
        last = self.n_layers - 1 if stop_after is None else stop_after
        for l in range(last + 1):
            layer = self.layers[l]
            a_in = self._rms(layer.input_layernorm, h, ("ln1", l), frozen, rec)
            h = h + self._attn(l, a_in, cos, sin, frozen, rec)
            x = self._rms(layer.post_attention_layernorm, h, ("ln2", l), frozen, rec)
            y = mlp_fn(l, x) if mlp_fn is not None else None
            if y is None:
                y = layer.mlp(x)
            h = h + y
            if "mlp_in" in capture:
                out.mlp_in[l] = x
            if "mlp_out" in capture:
                out.mlp_out[l] = y
            if "resid" in capture:
                out.resid[l] = h
        if stop_after is None and final != "none":
            if final in ("last", "last_normed"):
                hl = h[:, -1:]
                key_frozen = None if frozen is None else {("lnf",): frozen[("lnf",)][:, -1:]}
                normed = self._rms(self.norm, hl, ("lnf",), key_frozen, None)[:, 0]
                if rec is not None:  # record the full-sequence scale for completeness
                    self._rms(self.norm, h, ("lnf",), None, rec)
                out.final_normed = normed
                if final == "last":
                    out.logits = self.lm_head(normed)
            else:
                normed = self._rms(self.norm, h, ("lnf",), frozen, rec)
                out.final_normed = normed
                out.logits = self.lm_head(normed)
        out.frozen = rec
        return out


def mlp_hidden(layer_mod, x):
    """SwiGLU hidden activations a = silu(gate x) * (up x), and the gate factor silu(gate x)."""
    mlp = layer_mod.mlp
    s = mlp.act_fn(mlp.gate_proj(x))
    return s * mlp.up_proj(x), s
