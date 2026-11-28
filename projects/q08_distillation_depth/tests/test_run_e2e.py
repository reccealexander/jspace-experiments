"""End to end: every stage of run.py on tiny random Qwen3s (CPU), with the real
tokenizer, datasets, Phase 2 token sets and shared lens prompts. This is the same
code path as the smoke and main jobs; only sizes and model paths differ."""
import json
import os
import sys

import torch
import yaml

from conftest import tiny_qwen3

HERE = os.path.dirname(os.path.abspath(__file__))


def test_all_stages(tmp_path, tok):
    sys.path.insert(0, os.path.join(HERE, "..", "src"))
    import run
    from q08 import lensfit

    paths = {}
    for name, kw in {"student": dict(n_layers=4, seed=0), "teacher": dict(n_layers=6, hidden=96, seed=1),
                     "ref_donor": dict(n_layers=4, seed=2), "ref2_base": dict(n_layers=4, seed=3),
                     "ref2_donor": dict(n_layers=4, seed=4)}.items():
        paths[name] = str(tmp_path / "models" / name)
        tiny_qwen3(**kw).save_pretrained(paths[name])
    tlens = str(tmp_path / "teacher_lens.pt")
    lensfit.fit_lens_local(tiny_qwen3(n_layers=6, hidden=96, seed=1), tok, lensfit.load_prompts(n=1), tlens, dim_batch=96)
    cfg = yaml.safe_load(open(os.path.join(HERE, "..", "configs", "smoke.yaml")))
    cfg.update(out_dir=str(tmp_path / "out"), student=paths["student"], teacher=paths["teacher"], device="cpu",
               teacher_lens=tlens, seeds=[0, 1], existing_lenses={},
               references=[{"name": "ref", "base": paths["student"], "donor": paths["ref_donor"]},
                           {"name": "ref2", "base": paths["ref2_base"], "donor": paths["ref2_donor"]}])
    cfg["data"].update(n_train=16, n_eval_prompts=6, n_eval_texts=4, n_acc=3, eval_batch=2, gen_batch=4)
    cfg["teacher_rollouts"].update(max_new_tokens=6, batch=8)
    cfg["train"].update(steps=2, prompts_per_step=4, micro_batch=2, max_new_tokens=6, ckpt_steps=[1, 2], gen_batch=4,
                        lr=1e-3)
    cfg["arms"]["grpo"].update(prompts_per_step=2, group_size=2)
    cfg["eval"].update(max_new_tokens=6, max_positions=64)
    cfg["lens"].update(n_prompts=1, dim_batch=64, levels=["low", "high"])
    cfg["analysis"].update(n_tokens=120, n_proc_fit=150, n_proc_test=40, B=4, graft_texts=2)
    cfg["fingerprint"].update(n_perm=20)
    cpath = tmp_path / "cfg.yaml"
    yaml.safe_dump(cfg, open(cpath, "w"))
    sys.argv = ["run.py", "--config", str(cpath), "--stage", "all"]
    run.main()
    out = tmp_path / "out"
    assert (out / "ALL.DONE").exists()
    for run_name in ("fkl_s0", "rkl_s1", "sft_s0", "grpo_s1"):
        assert (out / "runs" / run_name / "DONE").exists()
    sel = json.load(open(out / "selection.json"))
    assert set(sel["selected"]["low"]) == {f"{a}_s{s}" for a in ("fkl", "rkl", "sft", "grpo") for s in (0, 1)}
    assert "grpo_s0" not in sel["selected"]["high"]
    e = json.load(open(out / "evals" / "rkl_s0@2.json"))
    assert len(e["act"]["cka_base"]) == 4 and len(e["weights"]["mlp"]) == 4 and e["output"]["on_policy"]["kl_to_base"] > 0
    b = json.load(open(out / "evals" / "base.json"))
    assert abs(b["output"]["on_policy"]["kl_to_base"]) < 1e-6 and max(b["weights"]["mlp"]) == 0
    a = json.load(open(out / "analysis" / "ref2.json"))
    assert len(a["lens"]["cka_base"]) == 3 and len(a["graft"]["revert"]) == 4
    assert abs(a["graft"]["specs"]["donor"]["recovery"] - 1) < 1e-5
    noise = json.load(open(out / "analysis" / "lens_noise.json"))
    assert len(noise["base_A_vs_B"]) == 3 and "paired_A" in noise
    fp = json.load(open(out / "fingerprint.json"))
    assert set(fp["low"]["all_features"]["queries"]) == {"ref", "ref2"}
    assert "permutation" in fp["low"]["all_features"]
    print("fingerprint features", fp["low"]["all_features"]["features"], "dropped", fp["low"]["all_features"]["dropped_features"])
    assert {"w_attn", "w_mlp", "res_change", "lens_geom_change", "toward_teacher"} <= set(fp["low"]["all_features"]["features"])
    # graft recovery is defined (finite) whenever the donor differs from the base; on random tiny models GRPO
    # gets reward 0 everywhere -> zero advantage -> no update, which is why graft features may be dropped here
    import math
    for f in os.listdir(out / "analysis"):
        if f == "lens_noise.json":
            continue
        g = json.load(open(out / "analysis" / f))["graft"]
        if g["specs"]["base"]["kl_donor"] > 0:
            assert all(math.isfinite(x) for x in g["revert"] + g["only"] + g["suffix"]), f
        else:
            assert f.startswith("grpo"), f
    assert max(json.load(open(out / "evals" / "grpo_s0@2.json"))["weights"]["mlp"]) == 0
    # idempotent: a second run skips all finished work
    run.main()
