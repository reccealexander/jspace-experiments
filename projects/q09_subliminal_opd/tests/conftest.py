import os
import sys

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


@pytest.fixture(scope="session")
def tok():
    from q09.common import load_tokenizer

    return load_tokenizer()


@pytest.fixture()
def tiny():
    from q09.common import load_model

    return load_model("tiny:2", dev="cpu")
