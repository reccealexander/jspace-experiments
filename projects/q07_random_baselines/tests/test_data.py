import numpy as np
import torch
from conftest import random_tokens

from q07.data import ActivationBuffer, TokenFile, capture_mlp, prepare_tokens
from q07.model import Replay


class FakeTok:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [1 + (ord(c) % 50) for c in text]


def test_prepare_tokens(tmp_path):
    p = str(tmp_path / "t.npy")
    shape = prepare_tokens(["hello world " * 2, "", "abc " * 50], FakeTok(), p, n_tokens=200, seq_len=32)
    arr = np.load(p)
    assert arr.shape == shape and arr.shape[1] == 32 and arr.shape[0] == 6
    assert (arr == 0).sum() >= 1  # document separator


def test_tokenfile_deterministic():
    arr = random_tokens(50, 16)
    a, b = TokenFile(arr, order_seed=1), TokenFile(arr, order_seed=1)
    assert torch.equal(a.rows(3, 5), b.rows(3, 5))
    assert not torch.equal(a.rows(0, 5), TokenFile(arr, order_seed=2).rows(0, 5))


def test_capture_matches_replay(tiny):
    ids = torch.randint(0, 256, (2, 9))
    xs, ys = capture_mlp(tiny, ids, [0, 2])
    o = Replay(tiny).run(ids)
    for l in (0, 2):
        assert torch.allclose(xs[l], o.mlp_in[l], atol=1e-5)
        assert torch.allclose(ys[l], o.mlp_out[l], atol=1e-5)


def test_buffer_shapes_and_refill(tiny):
    tf = TokenFile(random_tokens(64, 17), order_seed=0)
    buf = ActivationBuffer(tiny, [0, 1, 2], tf, cap_tokens=256, seqs_per_fwd=4, skip_first=1, device="cpu",
                           dtype=torch.float32)
    seen = 0
    for _ in range(10):
        x, y = buf.next(64)
        assert x.shape == (3, 64, 64) and y.shape == (3, 64, 64)
        seen += 64
    assert buf.seq_pos * 16 >= seen


def test_buffer_batch_larger_than_cap(tiny):
    tf = TokenFile(random_tokens(64, 17), order_seed=0)
    buf = ActivationBuffer(tiny, [0], tf, cap_tokens=32, seqs_per_fwd=2, skip_first=1, device="cpu",
                           dtype=torch.float32)
    for _ in range(3):
        x, y = buf.next(100)
        assert x.shape == (1, 100, 64)
