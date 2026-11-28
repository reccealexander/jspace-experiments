"""Fixtures: a tiny random-init Qwen3 (real Qwen3 tokenizer, hidden 64, 4 layers)
saved to disk, and a J-lens fitted on it with jlens's own estimator."""

import json
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
torch.set_num_threads(4)

TOKENIZER = os.environ.get("Q03_TEST_TOKENIZER", "Qwen/Qwen3-0.6B")
LENS_PROMPTS = [
    "The history of the region is long and complicated, with many kingdoms rising and falling over the centuries "
    "as trade routes shifted and new peoples arrived from the north and the east.",
    "In the early morning the fishermen pushed their boats into the harbour, checked the nets, and argued about "
    "the weather while the gulls circled overhead and the market slowly woke up.",
    "Scientists measured the temperature of the lake every week for ten years and found that the surface water "
    "had warmed steadily, changing which species of fish could survive there.",
]


@pytest.fixture(scope="session")
def tok():
    from transformers import AutoTokenizer

    t = AutoTokenizer.from_pretrained(TOKENIZER)
    if t.pad_token_id is None:
        t.pad_token = t.eos_token
    return t


def make_tiny(tok, seed=0, n_layers=4):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
                      tie_word_embeddings=True, eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"),
                      pad_token_id=tok.pad_token_id)
    m = Qwen3ForCausalLM(cfg)
    m.generation_config.eos_token_id = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    m.generation_config.pad_token_id = tok.pad_token_id
    return m.eval()


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory, tok):
    d = tmp_path_factory.mktemp("tiny_qwen3")
    m = make_tiny(tok)
    m.save_pretrained(d)
    tok.save_pretrained(d)
    return str(d)


@pytest.fixture()
def tiny(tiny_dir):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32, device_map="cpu").eval()


@pytest.fixture(scope="session")
def tiny_lens_dir(tmp_path_factory, tiny_dir, tok):
    import jlens
    from transformers import AutoModelForCausalLM

    d = tmp_path_factory.mktemp("tiny_lens")
    m = AutoModelForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32, device_map="cpu")
    lm = jlens.from_hf(m, tok)
    lens = jlens.fit(lm, LENS_PROMPTS, dim_batch=64)
    lens.save(os.path.join(d, "lens_n466.pt"))
    with open(os.path.join(d, "prompts.json"), "w") as f:
        json.dump(LENS_PROMPTS, f)
    return str(d)
