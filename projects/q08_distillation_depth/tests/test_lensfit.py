import os

import jlens
import torch
from jlens.fitting import jacobian_for_prompt

from q08 import lensfit

PROMPTS = ["The history of the river valley is long and full of quiet change; farmers, traders and monks "
           "all left their marks on the land over many centuries. " * 2,
           "In mathematics, a group is a set equipped with an operation that combines any two elements "
           "to form a third element, satisfying four conditions. " * 2,
           "Short."]


def test_fit_matches_direct_estimator_and_resumes(tiny, tok, tmp_path):
    m = tiny(n_layers=3)
    out = str(tmp_path / "lens.pt")
    lens = lensfit.fit_lens_local(m, tok, PROMPTS, out, dim_batch=64, save_every=1)
    assert lens.n_prompts == 2 and os.path.exists(out) and not os.path.exists(out + ".partial")
    lm = jlens.from_hf(m, tok)
    ref = [jacobian_for_prompt(lm, p, [0, 1], dim_batch=64)[0] for p in PROMPTS[:2]]
    for l in (0, 1):
        assert torch.allclose(lens.jacobians[l], (ref[0][l] + ref[1][l]) / 2, atol=1e-3)
    # resume: a partial state after 1 prompt finishes to the same lens
    out2 = str(tmp_path / "lens2.pt")
    st = {"sums": {l: ref[0][l].clone() for l in (0, 1)}, "n_done": 1, "next_idx": 1}
    torch.save(st, out2 + ".partial")
    lens2 = lensfit.fit_lens_local(m, tok, PROMPTS, out2, dim_batch=64)
    for l in (0, 1):
        assert torch.allclose(lens2.jacobians[l], lens.jacobians[l], atol=1e-3)


def test_shared_prompt_file_exists():
    ps = lensfit.load_prompts(n=100)
    assert len(ps) == 100 and len(set(ps)) == 100
    assert lensfit.load_prompts(start=100, n=100)[0] not in ps
