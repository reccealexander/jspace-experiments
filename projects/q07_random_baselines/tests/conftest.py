import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
torch.set_num_threads(4)

from q07.model import tiny_qwen3  # noqa: E402


@pytest.fixture(scope="session")
def tiny():
    return tiny_qwen3(n_layers=3, seed=0)


@pytest.fixture(scope="session")
def tiny1():
    return tiny_qwen3(n_layers=1, seed=1)


def random_tokens(n_rows, seq_len, vocab=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (n_rows, seq_len), generator=g).numpy().astype("uint32")
