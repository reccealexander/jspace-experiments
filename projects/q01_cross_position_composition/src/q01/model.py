"""A Qwen3 forward pass with residual perturbations at chosen (layer, position) sites,
routed through the switchable ops in `q01.tape`.

`Q3` wraps a loaded HF `Qwen3ForCausalLM`. It runs embed -> blocks -> final norm ->
lm_head itself (as `scripts/streamed.py` does), so there are no hidden extra calls to
the final norm, and it adds the perturbations directly to block outputs (the point
jlens records and `jspace.residual_edits` edits).

A perturbation is `Pert(layer, pos, vec)`: after block `layer`, add `coef * vec` to
the residual at position `pos`. `coef` is a tensor of shape [B] (batched) or a
0-d tensor (which may carry a forward-mode tangent or require grad).
"""

from __future__ import annotations

import types
from dataclasses import dataclass

import torch
import transformers
from transformers import AttentionInterface

from q01.tape import TAPE

ATTN_NAME = "q01_switchable"


def _attn_fn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if kwargs.get("sliding_window"):
        raise NotImplementedError("sliding-window attention is not supported")
    o, p = TAPE.attention(module.layer_idx, query, key, value, scaling, module.num_key_value_groups)
    return o.transpose(1, 2).contiguous(), p


AttentionInterface.register(ATTN_NAME, _attn_fn)


def _patch_norm(norm, site, group, layer):
    def forward(self, x):
        return TAPE.rmsnorm(site, group, layer, x, self.weight, self.variance_epsilon)

    norm.forward = types.MethodType(forward, norm)


def _patch_mlp(mlp, layer):
    def forward(self, x):
        return self.down_proj(TAPE.swiglu(layer, self.gate_proj(x), self.up_proj(x)))

    mlp.forward = types.MethodType(forward, mlp)


@dataclass
class Pert:
    layer: int
    pos: int
    vec: torch.Tensor  # [d]


class Q3:
    """Patched Qwen3. Use `Q3.load(name)` or `Q3(hf_model, tokenizer)`."""

    def __init__(self, hf, tok):
        if not hasattr(hf, "model") or not hasattr(hf.model, "layers"):
            raise TypeError("expected a Qwen3ForCausalLM")
        self.hf, self.tok = hf, tok
        self.decoder = hf.model
        self.layers = hf.model.layers
        self.n_layers = len(self.layers)
        self.d_model = hf.config.hidden_size
        hf.eval()
        for p in hf.parameters():
            p.requires_grad_(False)
        hf.set_attn_implementation(ATTN_NAME)
        for i, layer in enumerate(self.layers):
            _patch_norm(layer.input_layernorm, ("norm", i, "in"), "norm", i)
            _patch_norm(layer.post_attention_layernorm, ("norm", i, "post"), "norm", i)
            _patch_norm(layer.self_attn.q_norm, ("qknorm", i, "q"), "qknorm", i)
            _patch_norm(layer.self_attn.k_norm, ("qknorm", i, "k"), "qknorm", i)
            _patch_mlp(layer.mlp, i)
        _patch_norm(hf.model.norm, ("final",), "final", None)
        if tok is not None and getattr(tok, "bos_token_id", None) is not None and hasattr(tok, "add_bos_token"):
            tok.add_bos_token = True  # jlens.from_hf default (force_bos)

    @classmethod
    def load(cls, name, *, device="cpu", dtype=torch.float32):
        hf = transformers.AutoModelForCausalLM.from_pretrained(
            name, dtype=dtype, attn_implementation="eager", device_map=device)
        tok = transformers.AutoTokenizer.from_pretrained(name)
        return cls(hf, tok)

    @property
    def device(self):
        return self.decoder.embed_tokens.weight.device

    @property
    def dtype(self):
        return self.decoder.embed_tokens.weight.dtype

    def encode(self, text: str) -> torch.Tensor:
        return self.tok(text, return_tensors="pt").input_ids.to(self.device)

    # ----------------------------------------------------------------------------------
    def run(self, ids, perts=(), coefs=(), *, readout_pos=-1, record_layers=(), batch=None):
        """Logits at `readout_pos` ([B, V], or [V] if every coef is 0-d and batch is None).

        perts[i] is added after block perts[i].layer with coefficient coefs[i].
        `record_layers`: also return {layer: residual [B, T, d]} (block outputs).
        """
        if batch is None:
            batch = max([c.shape[0] for c in coefs if c.dim() == 1], default=1)
            squeeze = all(c.dim() == 0 for c in coefs)
        else:
            squeeze = False
        ids = ids.expand(batch, -1) if ids.shape[0] == 1 else ids
        T = ids.shape[1]
        h = self.decoder.embed_tokens(ids)
        pos_ids = torch.arange(T, device=ids.device)[None].expand(batch, -1)
        pe = self.decoder.rotary_emb(h, pos_ids)
        by_layer: dict[int, list] = {}
        for p, c in zip(perts, coefs, strict=True):
            by_layer.setdefault(p.layer, []).append((p, c))
        rec = {}
        for i, layer in enumerate(self.layers):
            h = layer(h, attention_mask=None, position_ids=pos_ids, position_embeddings=pe)
            if isinstance(h, tuple):
                h = h[0]
            for p, c in by_layer.get(i, ()):
                onehot = torch.zeros(T, 1, dtype=h.dtype, device=h.device)
                onehot[p.pos] = 1.0
                cc = c.reshape(-1, 1, 1) if c.dim() == 1 else c
                h = h + cc * onehot * p.vec.to(h.dtype)
            if i in record_layers:
                rec[i] = h
        z = self.hf.lm_head(self.decoder.norm(h[:, readout_pos]))
        if squeeze:
            z = z[0]
        return (z, rec) if record_layers else z

    @torch.no_grad()
    def record_clean(self, ids, layers=()):
        """Exact clean forward; stores every op's clean values on the tape (needed by
        linearized groups and frozen patterns). Returns (logits [V], {layer: resid [T, d]})."""
        TAPE.reset()
        TAPE.clean = {}
        TAPE.mode = "record"
        try:
            z, rec = self.run(ids, record_layers=tuple(layers) or (0,), batch=1)
        finally:
            TAPE.mode = "exact"
        return z[0], {l: r[0] for l, r in rec.items()}
