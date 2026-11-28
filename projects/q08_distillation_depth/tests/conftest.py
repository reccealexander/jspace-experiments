"""Shared fixtures: tiny random-init Qwen3 models with the real Qwen3 vocabulary, so
the real tokenizer, chat template and TokenBridge are exercised. CPU only."""
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import pytest  # noqa: E402
import torch  # noqa: E402

VOCAB = 151936


def tiny_qwen3(n_layers=4, hidden=64, seed=0, tie=True):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=n_layers,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=hidden // 4, max_position_embeddings=1024,
                      tie_word_embeddings=tie, rms_norm_eps=1e-6, attn_implementation="eager",
                      bos_token_id=151643, eos_token_id=151645, pad_token_id=151643)
    m = Qwen3ForCausalLM(cfg)
    with torch.no_grad():  # give the final norm a non-trivial gain
        m.model.norm.weight.uniform_(0.5, 1.5)
    return m.eval()


@pytest.fixture(scope="session")
def tok():
    import transformers
    return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")


@pytest.fixture
def tiny():
    return tiny_qwen3
