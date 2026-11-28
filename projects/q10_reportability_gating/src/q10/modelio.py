"""Model / lens loading and layer access. Works for plain HF Qwen3 models and for
peft-wrapped ones (the report-LoRA arm), so hooks and readouts never go through
``jlens.from_hf`` (which freezes every parameter, including LoRA weights)."""

from __future__ import annotations

import torch
import transformers
from jlens.lens import JacobianLens


def unwrap(hf):
    """The bare ``*ForCausalLM`` under any peft wrapper (LoRA layers stay injected)."""
    m = hf
    if hasattr(m, "get_base_model"):
        m = m.get_base_model()
    return m


def decoder(hf):
    return unwrap(hf).model  # Qwen3Model: embed_tokens, layers, norm


def layers(hf):
    return decoder(hf).layers


def lm_head(hf):
    return unwrap(hf).lm_head


def n_layers(hf) -> int:
    return unwrap(hf).config.get_text_config().num_hidden_layers


def d_model(hf) -> int:
    return unwrap(hf).config.get_text_config().hidden_size


def depth(hf, layer: int) -> float:
    return layer / (n_layers(hf) - 1)


def layers_in(hf, lo: float, hi: float, available=None) -> list[int]:
    out = [l for l in range(n_layers(hf)) if lo <= depth(hf, l) <= hi]
    if available is not None:
        out = [l for l in out if l in set(available)]
    return out


def load_model(name: str, *, device: str = "cuda", dtype: str = "bfloat16", adapter: str | None = None,
               attn: str = "sdpa"):
    """Load with ``device_map`` (never ``.cuda()``: it briefly doubles memory)."""
    tok = transformers.AutoTokenizer.from_pretrained(name)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        name, dtype=getattr(torch, dtype), device_map=device, attn_implementation=attn)
    hf.eval()
    if adapter:
        from peft import PeftModel

        hf = PeftModel.from_pretrained(hf, adapter)
        hf.eval()
    for p in hf.parameters():
        p.requires_grad_(False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return hf, tok


def load_lens(path: str) -> JacobianLens:
    return JacobianLens.load(path)


def device_of(hf) -> torch.device:
    return decoder(hf).embed_tokens.weight.device


@torch.no_grad()
def final_hidden(hf, input_ids, attention_mask=None):
    """Post-final-norm hidden states [B, T, d] (the LM head input), without
    materializing full-vocabulary logits for every position."""
    out = decoder(hf)(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    return out.last_hidden_state


def logits_at(hf, input_ids, positions, attention_mask=None) -> torch.Tensor:
    """fp32 logits at per-row positions: ``positions`` [B, K] -> [B, K, vocab]."""
    h = final_hidden(hf, input_ids, attention_mask)
    b = torch.arange(h.shape[0], device=h.device)[:, None]
    return lm_head(hf)(h[b, positions.to(h.device)]).float()
