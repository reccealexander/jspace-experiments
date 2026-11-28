import os

import pytest
import torch

from q07.lens_controls import fit_random_lens, perturb_faithfulness, rotated_lens, weights_fingerprint
from q07.model import randomize_model, tiny_qwen3


def _tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception:
        pytest.skip("Qwen3 tokenizer not cached")


PROMPTS = ["The quick brown fox jumps over the lazy dog. " * 4, "In 1905 Einstein published four papers that " * 4]


def test_fit_random_lens_and_fingerprint_guard(tmp_path):
    tok = _tok()
    m = tiny_qwen3(n_layers=2, vocab=len(tok), seed=0)
    randomize_model(m, mode="reinit", seed=0, scope="blocks")
    lens = fit_random_lens(m, tok, PROMPTS, str(tmp_path), n_prompts=2, dim_batch=16, max_seq_len=40,
                           compile=False)
    assert os.path.exists(tmp_path / "lens.pt") and lens.source_layers == [0]
    J = lens.jacobians[0]
    assert J.shape == (64, 64) and torch.isfinite(J).all()
    m2 = tiny_qwen3(n_layers=2, vocab=len(tok), seed=0)
    randomize_model(m2, mode="shuffle", seed=0, scope="blocks")
    assert weights_fingerprint(m2) != weights_fingerprint(m)
    with pytest.raises(RuntimeError):
        fit_random_lens(m2, tok, PROMPTS, str(tmp_path), n_prompts=2, dim_batch=16, max_seq_len=40, compile=False)


def test_rotated_lens_preserves_spectrum():
    J = {0: torch.randn(16, 16), 1: torch.randn(16, 16)}
    R = rotated_lens(J, seed=0)
    for l in J:
        assert torch.allclose(torch.linalg.svdvals(J[l]), torch.linalg.svdvals(R[l]), atol=1e-4)
        assert not torch.allclose(J[l], R[l])


def test_perturb_identity_exact_on_identity_blocks():
    """If every block is the identity map (all block weights zero), J = I and the logit lens
    predicts the patch exactly at the patched position."""
    m = tiny_qwen3(n_layers=3, seed=0)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if ".layers." in n and not n.endswith("norm.weight"):
                p.zero_()
    rows = [torch.randint(0, 256, (24,)) for _ in range(2)]
    eye = {l: torch.eye(64) for l in range(3)}
    res = perturb_faithfulness(m, {"identity": None, "eye": eye}, [0, 1], rows, n_dirs=4, skip=4)
    for n in ("identity", "eye"):
        assert all(abs(c - 1) < 1e-4 for c in res[n]["cos_same"]), res[n]
