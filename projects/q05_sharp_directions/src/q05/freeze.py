"""Freeze classes of nonlinearities (stop-gradient through their data-dependent factors) to
attribute where the second-order response g2 comes from ("where linearity breaks").

Detaching a factor leaves every forward value unchanged, so derivatives at the evaluation
point are those of the map with that factor held at its clean value:

  norm   every RMSNorm (block input/post-attention, q/k norms, final norm): 1/rms(x) frozen
  attn   attention probabilities frozen (softmax and the QK bilinear form drop out)
  mlp    SwiGLU gate act(gate(x)) frozen (the MLP becomes linear in up(x))

With all three frozen the residual-to-logit map of a Qwen3 model is linear, so g2 == 0
exactly (tested). Note that freezing also changes g1 (e.g. the radial term of RMSNorm), so
the single-freeze reductions of ||g2|| are an attribution, not an additive decomposition.
"""

from __future__ import annotations

import types
from contextlib import contextmanager

import torch


def _frozen_rmsnorm_forward(self, hidden_states):
    input_dtype = hidden_states.dtype
    hs = hidden_states.to(torch.float32) if input_dtype not in (torch.float32, torch.float64) else hidden_states
    variance = hs.pow(2).mean(-1, keepdim=True).detach()
    hs = hs * torch.rsqrt(variance + self.variance_epsilon)
    return self.weight * hs.to(input_dtype)


def _frozen_mlp_forward(self, x):
    return self.down_proj(self.act_fn(self.gate_proj(x)).detach() * self.up_proj(x))


def _frozen_eager_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    from transformers.models.qwen3.modeling_qwen3 import repeat_kv
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype).detach()
    attn_output = torch.matmul(attn_weights, value_states)
    return attn_output.transpose(1, 2).contiguous(), attn_weights


@contextmanager
def frozen(hf_model, parts=("norm", "attn", "mlp")):
    """Context manager; ``hf_model`` is the HF *ForCausalLM (``lens_model._hf_model``)."""
    import transformers.models.qwen3.modeling_qwen3 as mq
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    patched = []
    old_attn = None
    try:
        for m in hf_model.modules():
            name = type(m).__name__
            if "norm" in parts and name.endswith("RMSNorm"):
                patched.append(m)
                m.forward = types.MethodType(_frozen_rmsnorm_forward, m)
            elif "mlp" in parts and name.endswith("MLP") and hasattr(m, "gate_proj"):
                patched.append(m)
                m.forward = types.MethodType(_frozen_mlp_forward, m)
        if "attn" in parts:
            impl = hf_model.config._attn_implementation
            if impl != "eager" or "eager" in ALL_ATTENTION_FUNCTIONS:
                raise RuntimeError("attention freezing needs attn_implementation='eager' resolved via the "
                                   "module-level eager_attention_forward")
            old_attn = mq.eager_attention_forward
            mq.eager_attention_forward = _frozen_eager_attention
        yield
    finally:
        for m in patched:
            del m.forward  # fall back to the class method
        if old_attn is not None:
            mq.eager_attention_forward = old_attn
