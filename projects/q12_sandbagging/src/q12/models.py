"""Model loading helpers (CONVENTIONS: device_map at load time, never .cuda())."""

from __future__ import annotations

import torch
import transformers

DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}


def load_tokenizer(name: str):
    tok = transformers.AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(name: str, *, device: str = "cuda", dtype: str = "bfloat16"):
    model = transformers.AutoModelForCausalLM.from_pretrained(
        name, dtype=DTYPES[dtype], device_map=device, attn_implementation="sdpa")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def make_tiny_qwen3(path: str, *, n_layers: int = 6, hidden: int = 64, vocab: int = 151936, seed: int = 0):
    """Random-init Qwen3 for CPU tests (shares the real tokenizer's vocab size)."""
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(
        vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=n_layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=hidden // 4, max_position_embeddings=1024,
        tie_word_embeddings=True, rms_norm_eps=1e-6, initializer_range=0.2)
    model = transformers.Qwen3ForCausalLM(cfg)
    model.save_pretrained(path)
    return path
