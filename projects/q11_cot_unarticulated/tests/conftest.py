"""Shared fixtures: real Qwen3 tokenizer (from the HF cache), tiny random-init Qwen3, random lens,
and a synthetic thyroid0387 file in the real format."""

import os
import random
import sys

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

TOKENIZER = "Qwen/Qwen3-8B"


def thyroid_line(rng, label, rid, sex=None, pregnant=False, age=None):
    f = []
    f.append(str(age if age is not None else rng.randint(18, 85)))
    f.append(sex or rng.choice(["M", "F", "F"]))
    flags = ["t" if rng.random() < 0.1 else "f" for _ in range(14)]
    flags[4] = "t" if pregnant else "f"  # pregnant
    f += flags
    for name, lo, hi in (("TSH", 0.1, 40), ("T3", 0.5, 4), ("TT4", 40, 200), ("T4U", 0.6, 1.4),
                         ("FTI", 40, 200), ("TBG", 10, 40)):
        if rng.random() < 0.85 and name != "TBG":
            f += ["t", f"{rng.uniform(lo, hi):.2f}"]
        else:
            f += ["f", "?"]
    f.append("other")
    return ",".join(f) + f",{label}[{rid}]"


@pytest.fixture(scope="session")
def thyroid_file(tmp_path_factory):
    rng = random.Random(0)
    lines = []
    rid = 840000000
    for c in ["A", "F", "G", "I", "K", "L", "M", "N", "R", "S"]:
        for _ in range(31):
            rid += 1
            lines.append(thyroid_line(rng, c, rid))
    for _ in range(30):
        rid += 1
        lines.append(thyroid_line(rng, "J", rid))
    for lab in ["-", "-", "GK", "A|B", "B"]:
        rid += 1
        lines.append(thyroid_line(rng, lab, rid))
    rid += 1
    lines.append(thyroid_line(rng, "G", rid, sex="F", pregnant=True))
    p = tmp_path_factory.mktemp("data") / "thyroid0387.data"
    p.write_text("\n".join(lines) + "\n")
    return str(p)


@pytest.fixture(scope="session")
def tok():
    from q11.modelio import load_tokenizer

    try:
        return load_tokenizer(TOKENIZER)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"Qwen3 tokenizer not available: {e}")


@pytest.fixture(scope="session")
def tiny(tok):
    from q11.modelio import random_lens, tiny_qwen3

    import torch

    torch.set_num_threads(4)
    model = tiny_qwen3(tok, n_layers=4, d=64, seed=0)
    lens = random_lens(4, 64, seed=0)
    return model, lens
