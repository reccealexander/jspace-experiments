import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import pytest  # noqa: E402
import torch  # noqa: E402

TOKENIZER = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="session")
def tok():
    from q12.models import load_tokenizer
    return load_tokenizer(TOKENIZER)


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory):
    from q12.models import make_tiny_qwen3
    d = tmp_path_factory.mktemp("tiny")
    return make_tiny_qwen3(str(d / "model"))


@pytest.fixture()
def tiny(tiny_dir):
    from q12.models import load_model
    return load_model(tiny_dir, device="cpu", dtype="float32")


@pytest.fixture(scope="session")
def tiny_lens(tiny_dir, tmp_path_factory):
    """A random near-identity JacobianLens for the tiny model, saved like a real one."""
    from jlens.lens import JacobianLens
    g = torch.Generator().manual_seed(1)
    d, n = 64, 6
    J = {l: torch.eye(d) + 0.3 * torch.randn(d, d, generator=g) / d ** 0.5 for l in range(n - 1)}
    p = str(tmp_path_factory.mktemp("lens") / "lens.pt")
    JacobianLens(J, n_prompts=1, d_model=d).save(p, dtype=torch.float32)
    return p
