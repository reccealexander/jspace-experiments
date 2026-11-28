"""End-to-end Stage A / Stage B / analysis on the tiny model (same code path as the GPU jobs)."""

import json
import os

import pytest
import torch
import yaml

from conftest import make_tiny, tiny_lens

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROMPTS = ["the quick brown fox jumps over", "pack my box with five dozen jugs", "a long time ago in a galaxy far"]


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("q05")
    exp = tmp / "exp"
    exp.mkdir()
    items = [{"name": "a", "category": "c1", "prompt": PROMPTS[0], "intermediate": "fox", "answer": "dog",
              "swap_to": "cat", "swap_answer": "mouse"},
             {"name": "b", "category": "c2", "prompt": PROMPTS[1], "intermediate": "box", "answer": "lid",
              "swap_to": "jar", "swap_answer": "cap"}]
    (exp / "probe-swap.json").write_text(json.dumps({"items": items}))
    hf, tok, model = make_tiny(n_layers=4, d=32, seed=2)
    lens = tiny_lens(model)
    d = model.d_model
    sae_dir = tmp / "sae"
    sae_dir.mkdir()
    g = torch.Generator().manual_seed(0)
    for l in range(model.n_layers):
        torch.save({"W_enc": torch.randn(64, d, generator=g), "b_enc": torch.zeros(64),
                    "W_dec": torch.randn(d, 64, generator=g), "b_dec": torch.zeros(d)}, sae_dir / f"layer{l}.sae.pt")
    from q05.common import load_config
    base = load_config(os.path.join(ROOT, "configs", "smoke.yaml"))
    base.update({
        "device": "cpu", "dtype": "float64", "exp_dir": str(exp), "phase1c": None, "prompt_subset": None, "n_probe": 2, "n_wiki": 1,
        "depths": [0.4, 0.8], "_prompts": PROMPTS, "out": str(tmp / "local"), "out_global": str(tmp / "global"),
        "n_cov_prompts": 3, "_texts": [("lorem ipsum dolor sit amet " * 8)] * 3, "batch": 4, "batch_g2": 2,
        "hutchinson_probes": 4, "krylov": {"k": 6, "block": 4, "iters": 3},
    })
    base["directions"]["sae"] = {"path_template": str(sae_dir / "layer{layer}.sae.pt"), "k": 8}
    base["directions"]["sharp_variants"] = {"op": "F", "ks": [5], "families": ["jlens_active", "caa_concept"]}
    base["global"].update({"n_est": 2, "est_len": 12, "k": 6, "block": 4, "iters": 3, "chunk": 4,
                           "hutchinson_probes": 4, "k_replicate": 6, "k_sharp": 3, "n_replicate_prompts": 2,
                           "replicate_alphas": [1.0], "swap_variants": ["orig", "rm_k3", "only_k3", "randrm_k3"],
                           "swap_alphas": [2.0], "verbal": False})
    base["_neutral"] = ["describe the day", "tell me a story"]
    import jspace
    top = int(jspace.final_logits(model, model.encode(PROMPTS[0]))[-1].argmax())
    answer = chr(top - 1 + 96)  # CharTok inverse, so the clean model is "correct"
    base["_trials"] = {"probe_swap": [{"name": "t", "prompt": PROMPTS[0], "src": "fox", "tgt": "cat", "src_id": 5,
                                       "tgt_id": 9, "ctrl_id": 11, "answer": answer, "swap_answer": "mouse"}]}
    cfg_path = tmp / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(base))
    return tmp, str(cfg_path), (tok, model, lens)


def test_stage_a_runs_and_resumes(setup):
    from q05 import run_local
    tmp, cfg, pre = setup
    out = run_local.main(["--config", cfg], preloaded=pre)
    assert os.path.exists(os.path.join(out, "DONE"))
    files = sorted(f for f in os.listdir(out) if f.startswith("ctx_") and f.endswith(".json"))
    # 3 prompts x 2 positions x 2 layers
    assert len(files) == 12
    ctx = json.load(open(os.path.join(out, files[0])))
    rows = ctx["rows"]
    for fam in ["jlens_active", "jlens_inactive", "logit", "random", "random_sigma_0", "sae_active_0",
                "caa_sentiment"]:
        assert fam in rows, fam
    r = rows["jlens_active"]
    assert 0 <= r["eps"]["F"]["5"] <= 1 and len(r["r1"]) == 12 and r["kappa"] > 0
    last = [json.load(open(os.path.join(out, f))) for f in files]
    last = [c for c in last if c["last"]]
    assert all({"F", "G", "H", "R"} <= set(c["spectra"]) for c in last)
    assert any("caa_concept_rm_k5" in c["rows"] for c in last)
    assert any("freeze" in c["rows"]["jlens_active"] for c in last)
    # G Rayleigh quotient = gain^2 (exactness of the Phase 1c link)
    assert abs(r["rayleigh"]["G"] / r["gain"] ** 2 - 1) < 1e-6
    # resumable: a second call does no work and keeps DONE
    mtime = os.path.getmtime(os.path.join(out, files[0]))
    run_local.main(["--config", cfg], preloaded=pre)
    assert os.path.getmtime(os.path.join(out, files[0])) == mtime


def test_stage_b_runs(setup):
    from q05 import run_global
    tmp, cfg, pre = setup
    out = run_global.main(["--config", cfg], preloaded=pre)
    assert os.path.exists(os.path.join(out, "DONE"))
    rep = json.load(open(os.path.join(out, "replicate.json")))
    lay = next(iter(rep["layers"].values()))["alpha1"]
    assert 0 <= lay["eps"]["caa"]["3"] <= 1
    assert abs(lay["rayleigh_caa"]["F"] + lay["rayleigh_caa"]["R"] - lay["rayleigh_caa"]["H"]) < 1e-6 * max(
        1.0, abs(lay["rayleigh_caa"]["H"]))
    sw = json.load(open(os.path.join(out, "swaps.json")))
    assert "orig_a2" in sw["probe_swap"]["summary"]
    assert sw["probe_swap"]["summary"]["n_base_correct"] == 1
    assert sw["probe_swap"]["summary"]["orig_a2"]["kept_answer"][0] in (0.0, 1.0)
    assert sw["removed_energy_mean"]["orig"] < 1e-9
    assert sw["removed_energy_mean"]["rm_k3"] > 0


def test_analysis_runs(setup):
    from q05 import analysis
    tmp, cfg, _ = setup
    res = analysis.main(["--local", str(tmp / "local"), "--global", str(tmp / "global"), "--out", str(tmp / "a.json")])
    m = next(k for k in res if k != "global")
    assert "last/F/k5" in res[m]["h1"]
    assert "jlens_active" in res[m]["h1"]["last/F/k5"]
