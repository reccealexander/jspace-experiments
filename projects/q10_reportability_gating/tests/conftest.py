"""Shared fixtures: a tiny random-init Qwen3 (real Qwen3 tokenizer from HF_HOME, so
chat templates and token filters are the real ones) saved to disk, plus a J-lens
fitted on it with jlens's own estimator. CPU only."""

import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for p in (SRC, REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

import jlens  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402

TOKENIZER = "Qwen/Qwen3-0.6B"
LENS_PROMPTS = [
    "The history of the city goes back many centuries, and its old walls still stand along the river bank today. " * 2,
    "In mathematics, a prime number is a natural number greater than one that is not a product of two smaller numbers. " * 2,
]


def tiny_config(vocab_size, n_layers=6):
    return transformers.Qwen3Config(
        vocab_size=vocab_size, hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048,
        tie_word_embeddings=True, rms_norm_eps=1e-6)


@pytest.fixture(scope="session")
def tok():
    return transformers.AutoTokenizer.from_pretrained(TOKENIZER)


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory, tok):
    d = tmp_path_factory.mktemp("tiny_qwen3")
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(tiny_config(151936))
    model.save_pretrained(d)
    tok.save_pretrained(d)
    # lens fitted with jlens's estimator on a separate (frozen) copy
    hf = transformers.AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, device_map="cpu")
    lm = jlens.from_hf(hf, transformers.AutoTokenizer.from_pretrained(d))
    lens = jlens.fit(lm, LENS_PROMPTS, dim_batch=64, max_seq_len=64, checkpoint_every=None)
    lens.save(os.path.join(d, "lens.pt"))
    return str(d)


@pytest.fixture(scope="session")
def tiny(tiny_dir):
    from q10 import modelio

    hf, tk = modelio.load_model(tiny_dir, device="cpu", dtype="float32", attn="eager")
    lens = modelio.load_lens(os.path.join(tiny_dir, "lens.pt"))
    return hf, tk, lens
