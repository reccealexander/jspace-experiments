"""Shared fixtures: the real Qwen3 tokenizer (from HF_HOME, no download) and a
tiny random-init Qwen3 (6 layers, hidden 64) on CPU."""

import json
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for p in (SRC, REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

TOKENIZER = "Qwen/Qwen3-0.6B"

TEXTS = [
    ("The history of the river valley is long and varied. Farmers settled along its banks, "
     "built small villages, and traded grain with merchants who travelled from distant towns. ") * 2,
    ("In the winter of that year the expedition reached the northern coast, where the crew "
     "spent several weeks repairing the ship and mapping the bays and islands nearby. ") * 2,
    ("The orchestra performed the symphony in four movements, and the critics praised the "
     "conductor for the clarity of the strings and the restraint of the brass section. ") * 2,
]


@pytest.fixture(scope="session")
def tok():
    import transformers

    return transformers.AutoTokenizer.from_pretrained(TOKENIZER)


def make_tiny(tok, n_layers=6, seed=0):
    import transformers

    conf = transformers.Qwen3Config(
        vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
        tie_word_embeddings=True)
    torch.manual_seed(seed)
    m = transformers.Qwen3ForCausalLM(conf).float()
    m.eval()
    return m


@pytest.fixture
def tiny(tok):
    return make_tiny(tok)


@pytest.fixture(scope="session")
def wiki_json(tmp_path_factory):
    p = tmp_path_factory.mktemp("wiki") / "prompts.json"
    p.write_text(json.dumps(TEXTS))
    return str(p)
