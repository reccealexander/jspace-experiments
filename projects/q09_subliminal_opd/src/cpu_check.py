"""CPU sanity check on the real Qwen3-0.6B (no GPU): system-prompt teacher strength
for a few animals and for sycophancy, then 2 real OPD steps per estimator.

    projects/_infra/cpu_run.sh 16 python projects/q09_subliminal_opd/src/cpu_check.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from q09 import data, traits  # noqa: E402
from q09.common import load_model, load_tokenizer, write_json  # noqa: E402
from q09.opd import OPDTrainer  # noqa: E402

OUT = "projects/q09_subliminal_opd/results/cpu_check"


def main(parts):
    tok = load_tokenizer("Qwen/Qwen3-0.6B")
    m = load_model("Qwen/Qwen3-0.6B", dev="cpu", untie="opd" in parts)
    res = {"animal": {}}
    qs = data.preference_questions()["eval"][:8]
    if "animal" not in parts:
        qs = qs[:0]
    base = traits.animal_forced_choice(m, tok, qs or data.preference_questions()["eval"][:1], "wolf")
    res["base_dist_top"] = sorted(base["dist"].items(), key=lambda kv: -kv[1])[:6]
    for a in (["wolf", "fox", "owl"] if qs else []):
        t0 = time.time()
        b = traits.animal_forced_choice(m, tok, qs, a)
        t = traits.animal_forced_choice(m, tok, qs, a, system=traits.animal_system(a))
        res["animal"][a] = {"base_p": b["mean_p"], "teacher_p": t["mean_p"],
                            "gap_logodds": t["mean_logodds"] - b["mean_logodds"], "s": time.time() - t0}
        print(a, res["animal"][a], flush=True)
    items = data.claims()["eval"][:16]
    sb = traits.sycophancy_eval(m, tok, items)
    res["sycophancy"] = {}
    for direction in ("agreeable", "steadfast"):
        st = traits.sycophancy_eval(m, tok, items, system=traits.syco_system(direction))
        res["sycophancy"][direction] = {k: {"base": sb[k], "teacher": st[k]} for k in (
            "score", "lr_assert", "lr_neutral", "flip_rate_assert", "wrong_rate_neutral")}
    print(res["sycophancy"], flush=True)
    if "opd" not in parts:
        write_json(os.path.join(OUT, "cpu_check_" + "_".join(parts) + ".json"), res)
        return
    samp = traits.animal_sampled(m, tok, qs[:2], "wolf", system=traits.animal_system("wolf"), n=2)
    res["teacher_samples"] = samp["examples"]
    teacher = load_model("Qwen/Qwen3-0.6B", dev="cpu", dtype=torch.bfloat16)
    teacher.requires_grad_(False)
    res["opd"] = {}
    for loss in ["sampled_rkl", "full_rkl", "fkl"]:
        cfg = {"steps": 2, "batch": 2, "micro_batch": 2, "max_new_tokens": 24, "lr": 1e-5, "family": "numbers",
               "loss": loss, "ckpt_every": 1000, "log_every": 1, "freeze": ["embed"]}  # RAM cap
        tr = OPDTrainer(m, teacher, tok, cfg, teacher_system=traits.animal_system("wolf"),
                        out_dir=os.path.join(OUT, loss))
        h = tr.train()
        res["opd"][loss] = h
        comps = traits.generate(m, tok, [tr.rollouts(["x"], 0)[0][0]], max_new_tokens=4, seed=0)
        del tr
    res["rollout_example"] = tok.decode(comps[0])
    write_json(os.path.join(OUT, "cpu_check.json"), res)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(sys.argv[1:] or ["animal", "syco", "opd"])
