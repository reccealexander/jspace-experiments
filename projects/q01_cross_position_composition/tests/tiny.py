"""Tiny random-init Qwen3 models for CPU tests."""

import torch
import transformers


def tiny_config(vocab=97, layers=3, hidden=64, heads=4, kv=2, head_dim=16, inter=128):
    return transformers.Qwen3Config(
        vocab_size=vocab, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
        num_attention_heads=heads, num_key_value_heads=kv, head_dim=head_dim,
        max_position_embeddings=256, rms_norm_eps=1e-6, tie_word_embeddings=False,
        initializer_range=0.25, attn_implementation="eager")


def tiny_hf(dtype=torch.float64, seed=0, **kw):
    torch.manual_seed(seed)
    hf = transformers.Qwen3ForCausalLM(tiny_config(**kw)).to(dtype)
    with torch.no_grad():  # non-trivial norm gains so the norm terms are not degenerate
        for n, p in hf.named_parameters():
            if "norm" in n:
                p.uniform_(0.5, 1.5)
    hf.eval()
    return hf
