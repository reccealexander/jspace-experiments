"""End-to-end pipeline on tiny models: (1) the real NLA / AO / Patchscope / text-only
classes (output is gibberish, but every stage runs); (2) mock verbalizers that emit
scripted confabulations, so slots, readouts and the analysis have data."""

import json
import os

from conftest import tiny_config

from q06.pipeline import STAGES, Run, _jl_read
from q06.verbalizers import MockVerbalizer

NAT = ('<explanation>Military history about Napoleon at Waterloo with "the Duke of Wellington held the ridge". '
       'The text mentions Marshal Ney and Quatre Bras and the year 1814.\n'
       'Final token strongly expecting Brussels or Paris.</explanation>')
CLOSED = "<explanation>The answer is 1234 or Ottawa; the person likes Tacos and lives in Italy.</explanation>"


def _script(inp):
    return NAT if inp.activation is None or float(inp.activation.sum()) >= 0 else NAT.replace("Ney", "Grouchy")


def test_pipeline_real_verbalizers(tiny, tmp_path):
    cfg = tiny_config(tiny, str(tmp_path / "real"))
    run = Run(cfg)
    run.run(list(cfg["arms"]), STAGES)
    for arm, tgts in (("natural", ["base"]), ("uncertainty", ["base"]), ("finetuned", ["ft", "base"])):
        for t in tgts:
            d = tmp_path / "real" / arm / t
            for st in STAGES[1:]:
                assert (d / f"{st}.done").exists(), (arm, t, st)
            n_ctx = len(open(tmp_path / "real" / arm / "contexts.jsonl").readlines())
            gens = _jl_read(str(d / "gen_nla.jsonl"))
            n_pos = sum(len(json.loads(l)["positions"]) for l in open(tmp_path / "real" / arm / "contexts.jsonl"))
            assert len(gens) == 2 * n_pos and n_ctx > 0
            assert len(_jl_read(str(d / "gen_ao.jsonl"))) == n_pos * (2 if arm != "finetuned" else 1)
            assert len(_jl_read(str(d / "null_nla.jsonl"))) == 2
            s = json.load(open(d / "summary.json"))
            assert set(s["verbalizers"]) == {"nla", "nla_mb", "ao", "patchscope", "text_only"}
            assert len(_jl_read(str(d / "gen_nla_mb.jsonl"))) == n_pos
    # finetuned arm: closed-set beliefs exist for both targets and differ (the LoRA is active)
    b_ft = json.load(open(tmp_path / "real" / "finetuned" / "ft" / "beliefs.json"))
    b_b = json.load(open(tmp_path / "real" / "finetuned" / "base" / "beliefs.json"))
    k = next(iter(b_ft))
    assert b_ft[k] != b_b[k]
    # resume: rerunning does not duplicate generations
    d = tmp_path / "real" / "natural" / "base"
    os.remove(d / "verbalize.done")
    n_before = len(_jl_read(str(d / "gen_nla.jsonl")))
    Run(cfg).run(["natural"], ["verbalize"])
    assert len(_jl_read(str(d / "gen_nla.jsonl"))) == n_before


def test_pipeline_mock_confabulations(tiny, tmp_path):
    cfg = tiny_config(tiny, str(tmp_path / "mock"))
    cfg["verbalizers"] = {"nla": {**cfg["verbalizers"]["nla"], "n_null": 0}}
    cfg["candidates"]["n_random"] = 4
    over = {"nla": MockVerbalizer(lambda x: NAT, 151936, read_layer=2),
            "text_only": MockVerbalizer(lambda x: NAT.replace("Ney", "Soult"), 151936, read_layer=None, seed=1)}
    run = Run(cfg, verbalizer_overrides=over)
    run.run(["natural"], STAGES)
    d = tmp_path / "mock" / "natural" / "base"
    ment = _jl_read(str(d / "mentions.jsonl"))
    absent = {m["text"] for m in ment if m["verdict"] == "absent" and m["verbalizer"] == "nla"}
    assert {"Marshal Ney", "Quatre Bras"} <= absent
    rows = _jl_read(str(d / "scored.jsonl"))
    r = next(r for r in rows if r["text"] == "Marshal Ney")
    assert r["cand_source"][0] == "focal" and "random" in r["cand_source"]
    assert "Marshal Soult" in r["candidates"]  # the text-only reader's alternative
    for key in ("output", "jlens_read", "logit_read", "jlens_band", "jlens@1", "logit@2"):
        sc, rk = r["readouts"][key]
        assert len(sc) == len(r["candidates"]) and all(1 <= x <= 151937 for x in rk)
    assert len(r["slot_text"]) == len(r["candidates"]) and len(r["slot_self"]) == len(r["candidates"])
    s = json.load(open(d / "summary.json"))
    rk = s["verbalizers"]["nla"]["ranking"]
    assert "absent/context" in rk and "auc_vs_random" in rk["absent/context"]["jlens_read"]
    assert s["verbalizers"]["nla"]["confab_rate_context"][0] > 0
    assert "venn_absent_context" in rk and "auc_target_minus_text/jlens_read" in rk
    assert "point" in s["verbalizers"]["nla"]["auc_minus_textonly_false"]["jlens_band"]
    assert "f_in_target_topk" in r and "f_in_text_only" in r


def test_closed_set_arms_mock(tiny, tmp_path):
    cfg = tiny_config(tiny, str(tmp_path / "closed"))
    cfg["verbalizers"] = {"nla": {**cfg["verbalizers"]["nla"], "n_null": 0}}
    over = {"nla": MockVerbalizer(lambda x: CLOSED, 151936, read_layer=2),
            "text_only": MockVerbalizer(lambda x: CLOSED, 151936, read_layer=None, seed=1)}
    Run(cfg, verbalizer_overrides=over).run(["uncertainty", "finetuned"], STAGES)
    s = json.load(open(tmp_path / "closed" / "finetuned" / "ft" / "summary.json"))
    cs = s["verbalizers"]["nla"]["closed_set"]
    assert cs["n_false_claims"] > 0 and "is_target_runner_up" in cs and "is_stereotype" in cs
    assert 0 < cs["chance"] < 1 and "target_closed_set_accuracy" in s
    assert "disagreement_subset" in cs and s["truth_mention_rate"]["nla"][4] > 0
    sb = json.load(open(tmp_path / "closed" / "finetuned" / "base" / "summary.json"))
    assert "diff" in sb["truth_mention_rate_minus_ft"]["nla"]
    s = json.load(open(tmp_path / "closed" / "uncertainty" / "base" / "summary.json"))
    assert s["verbalizers"]["nla"]["closed_set"]["n_false_claims"] > 0
