"""Tiny random-init Qwen3 (fp64, eager) wrapped as a jlens model, plus a char tokenizer."""

import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

VOCAB = 97


def _install_exact_softmax():
    """HF eager attention computes the softmax in fp32 even for fp64 models, which adds ~1e-7
    rounding to every 'exact' derivative (RMSNorm likewise casts to fp32). For the exactness tests, use a softmax in the input
    dtype (identical code otherwise). Production runs are fp32, where this makes no difference."""
    import transformers.models.qwen3.modeling_qwen3 as mq

    def eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key_states = mq.repeat_kv(key, module.num_key_value_groups)
        value_states = mq.repeat_kv(value, module.num_key_value_groups)
        w = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            w = w + attention_mask
        w = torch.nn.functional.softmax(w, dim=-1)
        out = torch.matmul(w, value_states).transpose(1, 2).contiguous()
        return out, w

    mq.eager_attention_forward = eager

    def rms_forward(self, hidden_states):  # Qwen3RMSNorm casts to fp32 internally; keep fp64
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        return self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))

    mq.Qwen3RMSNorm.forward = rms_forward


_install_exact_softmax()


class CharTok:
    """Deterministic toy tokenizer: one token per character (ids 1..VOCAB-1)."""

    bos_token_id = None
    eos_token_id = 0

    def _ids(self, text):
        return [1 + (ord(c) % (VOCAB - 1)) for c in text]

    def __call__(self, text, return_tensors=None, truncation=False, max_length=None):
        ids = self._ids(text)
        if truncation and max_length:
            ids = ids[:max_length]

        class Enc:
            pass

        e = Enc()
        e.input_ids = torch.tensor([ids])
        return e

    def encode(self, text, add_special_tokens=False):
        return self._ids(text)

    def decode(self, ids, **kw):
        return "".join(chr(96 + (i % 26)) for i in ids)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "user: " + msgs[-1]["content"] + " assistant:"


def make_tiny(n_layers=3, d=32, seed=0, init=0.3, dtype=torch.float64):
    import jlens
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=d, intermediate_size=2 * d, num_hidden_layers=n_layers,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=d // 4, max_position_embeddings=256,
                      tie_word_embeddings=False, initializer_range=init, attn_implementation="eager")
    hf = Qwen3ForCausalLM(cfg).to(dtype).eval()
    with torch.no_grad():  # non-trivial norm gains so RMSNorm curvature is generic
        for m in hf.modules():
            if type(m).__name__.endswith("RMSNorm"):
                m.weight.uniform_(0.5, 1.5)
    hf.config._attn_implementation = "eager"
    tok = CharTok()
    return hf, tok, jlens.from_hf(hf, tok)


def tiny_lens(model, seed=1, dtype=torch.float32):
    import jlens
    g = torch.Generator().manual_seed(seed)
    d = model.d_model
    J = {l: (torch.eye(d) + 0.3 * torch.randn(d, d, generator=g)).to(dtype) for l in range(model.n_layers - 1)}
    return jlens.JacobianLens(jacobians=J, n_prompts=1, d_model=d)


@pytest.fixture(scope="module")
def tiny():
    hf, tok, model = make_tiny()
    return hf, tok, model


@pytest.fixture(scope="module")
def ids():
    g = torch.Generator().manual_seed(3)
    return torch.randint(1, VOCAB, (1, 9), generator=g)
