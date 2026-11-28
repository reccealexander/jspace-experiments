"""End-to-end CPU runs of every stage on the tiny assets, with the tiny NLA (same code path
as the GPU jobs; only sizes and model paths differ)."""

import json
import os

import pytest
import yaml
from conftest import NLA_LAYER, PROMPTS

import run

TEXTS = [{"source": "inline", "texts": [p * 3 for p in PROMPTS]}]


def _run(tmp_path, cfg):
    p = tmp_path / "cfg.yaml"
    yaml.safe_dump(cfg, open(p, "w"))
    run.main(["--config", str(p)])
    assert os.path.exists(os.path.join(cfg["out"], "DONE"))
    return json.load(open(os.path.join(cfg["out"], "summary.json")))


def base(tiny, tiny_nla, out, **kw):
    cfg = dict(model=tiny["dir"], lens=tiny["lens_path"], device="cpu", dtype="float32", attn="eager",
               verbalizer=tiny_nla, layer=NLA_LAYER, out=str(out), max_new_tokens=8, verbalizer_batch=4)
    cfg.update(kw)
    return cfg


def test_stage_decompose(tmp_path, tiny, tiny_nla):
    cfg = base(tiny, tiny_nla, tmp_path / "A", stage="decompose", texts=TEXTS, min_pos=20, pos_per_doc=3,
               ranks=[4, "e50", 32], primary_rank=8, cone_k=[4], n_boot=10)
    s = _run(tmp_path, cfg)
    assert s["n"] == 9 and 8 in s["ranks"]
    assert set(s["fve_vs_input"]) >= {"full", "sub8/J", "sub8/perp", "cone4/J", "rand8/perp", "pca8/J", "logit8/J"}
    assert {"J8", "Jperp8", "rand8", "pca8", "full"} <= set(s["subspace_fve_full"])
    assert "attribution" in s["claims"]["cone4"]
    # resumability: rerun is a no-op once DONE; removing DONE recomputes from caches only
    os.remove(os.path.join(cfg["out"], "DONE"))
    s2 = _run(tmp_path, cfg)
    assert s2["fve_vs_input"]["full"] == s["fve_vs_input"]["full"]


def test_stage_decompose_lens_stub(tmp_path, tiny, tiny_nla):
    cfg = base(tiny, tiny_nla, tmp_path / "A0", stage="decompose", texts=TEXTS, min_pos=20, pos_per_doc=2,
               ranks=[4], primary_rank=4, cone_k=[4], verbalizer="jlens")
    s = _run(tmp_path, cfg)
    assert "fve_vs_input" not in s and s["parse_rate"]["full"] == 1.0


def test_stage_inject(tmp_path, tiny, tiny_nla, tiny_ao):
    cfg = base(tiny, tiny_nla, tmp_path / "B", stage="inject", carriers=TEXTS, carrier_tokens=40, n_concepts=3,
               read_layers=[2, 3], alphas=[0.5], report_alphas=[0.5], generate_alphas=[0.5], report_tokens=6,
               rank=8, cone_k=4, clamp=True, ao_adapter=tiny_ao, ao_layer=3)
    s = _run(tmp_path, cfg)
    t = s["table"]
    assert {"full@0.5", "cone4/J@0.5", "cone4/perp@0.5", "sub8/J@0.5", "random@0.5"} <= set(t)
    e = t["cone4/perp@0.5"]
    for k in ("uplift", "jlens_auroc_L2", "probe_acc_L3", "nla_named", "ao_named", "self_report_forced_top1",
              "self_report_forced_top1_clamped", "self_report_named"):
        assert k in e, k


def test_stage_reader(tmp_path, tiny, tiny_nla, tiny_ao):
    cfg = base(tiny, tiny_nla, tmp_path / "C", stage="reader", plant_layer=1, read_layers=[1, 2, 3],
               organisms=[{"rule": "xor", "dirs": "jout"}, {"rule": "linear", "dirs": "sem"}],
               n_train=16, n_test=8, n_probe_train=16, steps=3, batch=4, alpha=0.5, lora_r=4,
               jacobian_texts=TEXTS, control_texts=TEXTS, ao_adapter=tiny_ao, ao_layer=3)
    s = _run(tmp_path, cfg)
    o = s["organisms"]["xor_jout"]
    for k in ("acc", "acc_ablated", "probe", "jdir", "self_report_forced", "nla_color_correct", "ao_color_acc"):
        assert k in o, k
    assert "mlp_L2" in o["probe"] and "trained_v1_norm" in o["jdir"] and "linear_L2" in o["probe_untrained"]
