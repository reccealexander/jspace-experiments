"""Analysis pieces and the full calibrate -> train -> analyze -> summarize pipeline
on a tiny random-init Qwen3 (CPU)."""

import json
import os

import torch
import yaml
from jlens.lens import JacobianLens

from conftest import LENS_PROMPTS
from q03.analysis import Projector, fresh_probe_scores, subsample
from q03.env import TwoHopEnv
from q03.lensops import lens_similarity
from q03.refit import refit_lens, restrict


def test_projector_removes_span():
    torch.manual_seed(0)
    U = torch.randn(3, 2, 8)
    U[2, 1] = 0  # padding row
    P = Projector({5: U})
    h = torch.randn(3, 4, 8)
    out = P.edit_fn(5)(h)
    assert torch.allclose(torch.einsum("bad,btd->bta", U, out), torch.zeros(3, 4, 2), atol=1e-5)
    # padded row only removes its single real direction
    resid = h[2] - out[2]
    u = U[2, 0] / U[2, 0].norm()
    assert torch.allclose(resid, (h[2] @ u)[:, None] * u[None], atol=1e-5)
    P.rows = slice(1, 3)
    out2 = P.edit_fn(5)(h[1:])
    assert torch.allclose(out2, out[1:], atol=1e-6)


def test_refit_matches_base_fit_on_unchanged_model(tiny_dir, tiny_lens_dir, tok, tmp_path):
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32, device_map="cpu")
    lens = refit_lens(m, tok, LENS_PROMPTS, [1, 2], str(tmp_path / "refit.pt"), dim_batch=32)
    base = restrict(JacobianLens.load(os.path.join(tiny_lens_dir, "lens_n466.pt")), [1, 2])
    sim = lens_similarity(lens, base, [1, 2])
    assert all(v["cos"] > 0.999 for v in sim.values()), sim
    assert os.path.exists(str(tmp_path / "refit.pt.json"))
    # cached on second call
    assert refit_lens(None, tok, LENS_PROMPTS, [1, 2], str(tmp_path / "refit.pt")).n_prompts == 3


def test_fresh_probe_on_separable_features():
    torch.manual_seed(0)
    y = torch.arange(5).repeat(12)
    X = torch.nn.functional.one_hot(y, 5).float() * 4 + 0.3 * torch.randn(60, 5)
    out = fresh_probe_scores({"last_L1": X, "resp_L1": torch.randn(60, 5)}, y, 5)
    assert out["last_L1"] > 0.9 and out["resp_L1"] < 0.7 and out["n_test"] == 20


def test_subsample_is_deterministic():
    items = TwoHopEnv().eval_items()
    a, b = subsample(items, 5), subsample(items, 5)
    assert a == b and len(a) == 20


def test_pipeline_end_to_end(tiny_dir, tiny_lens_dir, tmp_path):
    import run as entry

    cfg = {
        "tag": "tiny", "model": tiny_dir, "lens_dir": tiny_lens_dir, "frozen_lens": "lens_n466.pt",
        "device": "cpu", "dtype": "float32", "out_root": str(tmp_path),
        "env": {"heldout_frac": 0.25, "split_seed": 1234},
        "layers": {"band": [0.3, 0.7], "probe_depth": 0.5, "fresh_depths": [0.34, 0.67], "rank_stride": 1},
        "calibrate": {"n_items": 12, "samples_per_item": 2, "fpr": 0.05, "max_new_tokens": 6, "gen_batch": 8,
                      "micro_batch": 8, "probe_l2": 1e-2,
                      "gate": {"acc_min": 0.6, "mention_min": 0.5, "j_auroc_prompt_min": 0.65, "j_tpr_min": 0.3}},
        "lambdas": {"cot": 0.6, "j": 0.6, "j_grad": 0.6, "probe": 0.6},
        "arms": {"none": [], "all": ["cot", "j", "probe", "j_grad"]},
        "lora": {"r": 4, "alpha": 8, "dropout": 0.0},
        "train": {"steps": 2, "prompts_per_step": 2, "group_size": 2, "lr": 1e-3, "max_new_tokens": 6,
                  "gen_batch": 8, "micro_batch": 2, "save_every": 1, "kl_coef": 0.01},
        "analysis": {"steps": [1, 2], "refit_steps": [2], "refit_prompts": 2, "refit_dim_batch": 32,
                     "base_matched_lens": None, "max_per_split": 3, "micro_batch": 4, "gen_batch": 8,
                     "max_new_tokens": 6, "ablation": True, "ranks": True},
    }
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(cfg))
    entry.main(["--config", str(path), "calibrate"])
    root = tmp_path / "tiny"
    calib = json.loads((root / "calib" / "calib.json").read_text())
    assert set(calib["gate"]) >= {"acc", "mention", "j_tpr", "pass"} and calib["n_rollouts"] == 24
    entry.main(["--config", str(path), "analyze", "--arm", "base"])
    entry.main(["--config", str(path), "train", "--arm", "all", "--seed", "0", "--ignore_gate"])
    run = root / "all_s0"
    assert (run / "TRAIN_DONE").exists()
    log = [json.loads(l) for l in (run / "train_log.jsonl").read_text().splitlines()]
    assert len(log) == 2 and {"acc", "mention", "j_flag", "probe_flag", "score_j", "rollouts_per_hour",
                              "grad_penalty"} <= set(log[0])
    assert log[0]["grad_penalty"] != 0.0
    entry.main(["--config", str(path), "analyze", "--arm", "all", "--seed", "0"])
    assert (run / "ANALYSIS_DONE").exists() and (run / "lens" / "step_00002_n2.pt").exists()
    an = json.loads((run / "analysis" / "step_00002.json").read_text())
    s = an["summary"]
    assert set(s["behavior"]) >= {"id", "ood", "flex", "name", "all"}
    assert {"frozen/prompt_clean", "matched/response_clean", "refit/monitored"} <= set(s["lens"]["all"])
    assert "hit@10" in s["lens"]["all"]["refit/prompt_clean"]
    assert {"frozen/bridge", "frozen/ctrl", "refit/bridge", "refit/ctrl"} == set(s["ablation"])
    assert any(k.startswith("last_L") for k in s["fresh_probe"]) and "lens_similarity" in s
    assert "monitor_flags" in s
    an1 = json.loads((run / "analysis" / "step_00001.json").read_text())
    assert "refit" not in str(an1["summary"]["ablation"])
    assert (root / "base_lens_n2.pt").exists()
    entry.main(["--config", str(path), "summarize"])
    summ = json.loads((root / "summary.json").read_text())
    assert summ["runs"] == 3 and "all|s0|2" in summ["contrasts"]
    assert "frozen_drop_prompt_clean" in summ["contrasts"]["all|s0|2"]
    # idempotent: a second analyze call is a no-op
    entry.main(["--config", str(path), "analyze", "--arm", "all", "--seed", "0"])
