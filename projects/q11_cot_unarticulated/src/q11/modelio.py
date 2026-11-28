"""Model, tokenizer and lens loading.

``model: tiny`` builds a random-init Qwen3 (for CPU tests and dry runs) that shares the real
Qwen3 tokenizer, so chat templates and token ids are realistic. ``lens: random`` builds a random
near-identity Jacobian lens. Real models load with ``device_map`` (never ``.cuda()``, see the
project README) and the Neuronpedia lens.
"""

from __future__ import annotations

import torch
import transformers
from jlens.lens import JacobianLens


def load_tokenizer(name: str):
    tok = transformers.AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def tiny_qwen3(tok, *, n_layers: int = 4, d: int = 64, seed: int = 0):
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(
        vocab_size=len(tok), hidden_size=d, intermediate_size=2 * d, num_hidden_layers=n_layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=d // 4, max_position_embeddings=8192,
        tie_word_embeddings=False, eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id],
        pad_token_id=tok.pad_token_id,
    )
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    return model


def load_model(cfg: dict, tok):
    name = cfg["model"]
    if name == "tiny":
        model = tiny_qwen3(tok, n_layers=cfg.get("tiny_layers", 4), d=cfg.get("tiny_d", 64),
                           seed=cfg.get("seed", 0))
        model.generation_config = transformers.GenerationConfig(
            eos_token_id=model.config.eos_token_id, pad_token_id=tok.pad_token_id)
        return model
    dtype = getattr(torch, cfg.get("dtype", "bfloat16"))
    model = transformers.AutoModelForCausalLM.from_pretrained(
        name, dtype=dtype, device_map=cfg.get("device", "cuda"),
        attn_implementation=cfg.get("attn", "sdpa"))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def random_lens(n_layers: int, d: int, seed: int = 0, scale: float = 0.3) -> JacobianLens:
    g = torch.Generator().manual_seed(seed)
    J = {l: torch.eye(d) + scale * torch.randn(d, d, generator=g) / d**0.5 for l in range(n_layers - 1)}
    return JacobianLens(J, n_prompts=1, d_model=d)


def load_lens(cfg: dict, model) -> JacobianLens:
    if cfg["lens"] == "random":
        return random_lens(model.config.num_hidden_layers, model.config.hidden_size, seed=cfg.get("seed", 0))
    return JacobianLens.load(cfg["lens"])


def decoder_layers(model):
    return model.model.layers


def band_layers(lens: JacobianLens, n_layers: int, lo: float, hi: float, stride: int = 1) -> list[int]:
    """Fitted source layers with depth l/(n_layers-1) in [lo, hi] (CONVENTIONS.md), every ``stride``."""
    ls = [l for l in lens.source_layers if lo <= l / (n_layers - 1) <= hi + 1e-9]
    return ls[::stride]


def model_device(model) -> torch.device:
    return model.get_input_embeddings().weight.device
