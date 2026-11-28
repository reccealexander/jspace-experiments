"""Regenerate jobs.json (python projects/q03_obfuscation_pressure/src/make_jobs.py).

Hour estimates are GB10 extrapolations (see PLAN.md, compute table); rescale them
from the smoke run's train_log.jsonl (t_gen / t_score / t_train, rollouts_per_hour).
"""

import json
import os

P = "q03_obfuscation_pressure"
D = f"projects/{P}"
RUN = f"python {D}/src/run.py"
MAIN = f"{D}/configs/main.yaml"
M17 = "Qwen/Qwen3-1.7B"
R = f"{D}/results/main_1p7b"

# Stage-1 runs, in priority order: seed 0 of the four core arms is the decisive first pass
STAGE1 = [("none", 0), ("cot", 0), ("cot_j", 0), ("cot_jgrad", 0),
          ("none", 1), ("cot", 1), ("cot_j", 1), ("cot_jgrad", 1), ("cot_probe", 0)]
DESC = {
    "none": "no penalty (drift control: same RL, no monitor in the reward)",
    "cot": "CoT regex monitor penalty (H1: text eviction only?)",
    "cot_j": "CoT + frozen J-lens monitor in the reward (policy-gradient pressure on J-space)",
    "cot_jgrad": "CoT + differentiable J-lens penalty (white-box pressure on J-space)",
    "cot_probe": "CoT + frozen linear-probe monitor in the reward (reference to Obfuscation Atlas)",
    "j": "frozen J-lens monitor alone (no text monitor)",
}


def job(id, stage, cmd, cpu, gpu, hours, deps, marker, models, desc, resumable=True):
    return {"id": id, "stage": stage, "cmd": cmd, "cpu_gb": cpu, "gpu_gb": gpu, "est_hours": hours,
            "depends_on": deps, "done_marker": marker, "models": models, "resumable": resumable,
            "description": desc}


def main():
    jobs = [job("q03.smoke", "smoke",
                f"{RUN} --config {D}/configs/smoke.yaml all --arm all --seed 0 --ignore_gate",
                16, 12, 0.4, [], f"{D}/results/smoke/DONE", ["Qwen/Qwen3-0.6B"],
                "Every stage on Qwen3-0.6B: calibrate, base analysis, 4 GRPO steps with all penalties "
                "(cot, j, probe, j_grad), 2 checkpoint analyses incl. a 3-prompt lens refit, summary. "
                "Logs rollouts/hour for rescaling est_hours.")]
    tp = f"--set tag=throughput_1p7b"
    jobs.append(job("q03.throughput_1p7b", "smoke",
                    f"{RUN} --config {MAIN} calibrate {tp} calibrate.n_items=32 && "
                    f"{RUN} --config {MAIN} train --arm cot_jgrad --seed 0 --ignore_gate --max_steps 3 {tp} && "
                    f"touch {D}/results/throughput_1p7b/DONE",
                    16, 24, 0.3, ["q03.smoke"], f"{D}/results/throughput_1p7b/DONE", [M17],
                    "Measures real 1.7B step time (64 rollouts; gen / score / train split in train_log.jsonl) on the "
                    "most expensive arm (white-box J penalty + KL). Use it to rescale est_hours of all main jobs."))
    jobs.append(job("q03.calibrate", "main", f"{RUN} --config {MAIN} calibrate", 16, 16, 0.3, ["q03.smoke"],
                    f"{R}/calib/DONE", [M17],
                    "Base-model monitors (J threshold, probe fit) + premise gate (accuracy, verbalization, "
                    "J-readability of the bridge at clean positions). Train jobs refuse to start if the gate fails."))
    jobs.append(job("q03.analyze.base", "main", f"{RUN} --config {MAIN} analyze --arm base", 16, 16, 0.3,
                    ["q03.calibrate"], f"{R}/base/ANALYSIS_DONE", [M17],
                    "Step-0 measurements shared by all arms (frozen vs matched lens = base lens_n50)."))
    an_ids = ["q03.analyze.base"]
    for arm, seed in STAGE1:
        tid, aid = f"q03.train.{arm}.s{seed}", f"q03.analyze.{arm}.s{seed}"
        jobs.append(job(tid, "main", f"{RUN} --config {MAIN} train --arm {arm} --seed {seed}", 16, 24, 1.8,
                        ["q03.calibrate"], f"{R}/{arm}_s{seed}/TRAIN_DONE", [M17],
                        f"LoRA GRPO, 200 steps x 64 rollouts: {DESC[arm]}. Checkpoints every 25 steps (resumable)."))
        jobs.append(job(aid, "main", f"{RUN} --config {MAIN} analyze --arm {arm} --seed {seed}", 16, 20, 0.6,
                        [tid], f"{R}/{arm}_s{seed}/ANALYSIS_DONE", [M17],
                        "Steps 100 and 200: behavior, J-activation (frozen / matched / refit lens), fresh probes, "
                        "J-ablation; 50-prompt band-layer lens refit at step 200."))
        an_ids.append(aid)
    jobs.append(job("q03.summarize", "main", f"{RUN} --config {MAIN} summarize", 4, 0, 0.05, an_ids,
                    f"{R}/SUMMARY.md", [], "CPU-only: tables and paired bootstrap contrasts across arms."))
    # follow-ups (beyond the Stage-1 budget)
    for arm, seed in [("j", 0), ("cot_probe", 1)]:
        tid = f"q03.train.{arm}.s{seed}"
        jobs.append(job(tid, "followup", f"{RUN} --config {MAIN} train --arm {arm} --seed {seed}", 16, 24, 1.8,
                        ["q03.calibrate"], f"{R}/{arm}_s{seed}/TRAIN_DONE", [M17], f"Follow-up: {DESC[arm]}."))
        jobs.append(job(f"q03.analyze.{arm}.s{seed}", "followup",
                        f"{RUN} --config {MAIN} analyze --arm {arm} --seed {seed}", 16, 20, 0.6, [tid],
                        f"{R}/{arm}_s{seed}/ANALYSIS_DONE", [M17], "Follow-up analysis."))
    cfg4 = f"{D}/configs/main_4b.yaml"
    R4 = f"{D}/results/main_4b"
    jobs.append(job("q03.4b.calibrate", "followup", f"{RUN} --config {cfg4} calibrate", 24, 24, 0.5,
                    ["q03.calibrate"], f"{R4}/calib/DONE", ["Qwen/Qwen3-4B"],
                    "Scale-up / gate fallback: Qwen3-4B with the Neuronpedia lens as the frozen monitor."))
    jobs.append(job("q03.4b.analyze.base", "followup", f"{RUN} --config {cfg4} analyze --arm base", 24, 30, 1.5,
                    ["q03.4b.calibrate"], f"{R4}/base/ANALYSIS_DONE", ["Qwen/Qwen3-4B"],
                    "Includes the 50-prompt base refit (no matched 4B snapshot exists), dim_batch 16."))
    for arm in ("none", "cot", "cot_j", "cot_jgrad"):
        tid = f"q03.4b.train.{arm}.s0"
        jobs.append(job(tid, "followup", f"{RUN} --config {cfg4} train --arm {arm} --seed 0", 24, 40, 2.7,
                        ["q03.4b.calibrate"], f"{R4}/{arm}_s0/TRAIN_DONE", ["Qwen/Qwen3-4B"], f"4B: {DESC[arm]}."))
        jobs.append(job(f"q03.4b.analyze.{arm}.s0", "followup",
                        f"{RUN} --config {cfg4} analyze --arm {arm} --seed 0", 24, 30, 1.6,
                        [tid, "q03.4b.analyze.base"], f"{R4}/{arm}_s0/ANALYSIS_DONE", ["Qwen/Qwen3-4B"],
                        "4B analysis incl. 50-prompt refit at step 200."))
    out = {"project": P, "jobs": jobs}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "jobs.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    main_h = sum(j["est_hours"] for j in jobs if j["stage"] == "main")
    print(f"{len(jobs)} jobs, {main_h:.2f} GPU-h in main")


if __name__ == "__main__":
    main()
