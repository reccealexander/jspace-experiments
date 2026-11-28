"""Regenerate jobs.json (run locally: python scripts/make_jobs.py)."""
import json
import os

P = "projects/q08_distillation_depth"
RUN = f"python {P}/src/run.py"
R = f"{P}/results"
M_06, M_4B = "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-4B"
jobs = [
    dict(id="q08.download", stage="download", cmd=f"python {P}/scripts/fetch.py", cpu_gb=4, gpu_gb=0, est_hours=0.1,
         depends_on=[], done_marker=f"{R}/download/DONE", models=[M_06], resumable=True,
         description="Qwen3-0.6B-Base weights + GSM8K + Dolly-15k into HF_HOME (already fetched 2026-11-28)"),
    dict(id="q08.smoke", stage="smoke", cmd=f"{RUN} --config {P}/configs/smoke.yaml --stage all", cpu_gb=16, gpu_gb=36,
         est_hours=0.45, depends_on=["q08.download"], done_marker=f"{R}/smoke/ALL.DONE",
         models=[M_06, M_4B, "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B"], resumable=True,
         description="Every stage on 0.6B-Base with a 4B teacher: 2 steps per arm (1 seed), n=2 lenses, small analysis; logs per-step timings"),
    dict(id="q08.data", stage="main",
         cmd=f"{RUN} --config {P}/configs/main.yaml --stage data && {RUN} --config {P}/configs/main.yaml --stage teacher_rollouts",
         cpu_gb=16, gpu_gb=24, est_hours=0.6, depends_on=["q08.smoke"], done_marker=f"{R}/main/teacher_rollouts.DONE",
         models=[M_4B], resumable=True, description="Prompt pools; Qwen3-4B T=1 rollouts for 12.8k train prompts (SFT data) and 256 eval prompts"),
    dict(id="q08.lens_base", stage="main", cmd=f"{RUN} --config {P}/configs/main.yaml --stage lens_base", cpu_gb=16,
         gpu_gb=16, est_hours=0.7, depends_on=["q08.smoke"], done_marker=f"{R}/main/lens_base.DONE", models=[M_06],
         resumable=True, description="J-lens for Qwen3-0.6B-Base on prompt sets A (1-100) and B (101-200): base lens + lens-noise floor"),
]
hours = {"fkl": 1.2, "rkl": 1.2, "sft": 0.2, "grpo": 1.3}
for arm, h in hours.items():
    for seed in (0, 1):
        jobs.append(dict(id=f"q08.train.{arm}.s{seed}", stage="main",
                         cmd=f"{RUN} --config {P}/configs/main.yaml --stage train --arm {arm} --seed {seed}",
                         cpu_gb=16, gpu_gb=36 if arm != "sft" else 24, est_hours=h, depends_on=["q08.data"],
                         done_marker=f"{R}/main/runs/{arm}_s{seed}/DONE", models=[M_06] + ([M_4B] if arm in ("fkl", "rkl") else []),
                         resumable=True, description=f"{arm.upper()} arm, seed {seed}, full FT of 0.6B-Base; log-spaced checkpoints"))
trains = [j["id"] for j in jobs if j["id"].startswith("q08.train.")]
jobs += [
    dict(id="q08.eval", stage="main",
         cmd=f"{RUN} --config {P}/configs/main.yaml --stage eval && {RUN} --config {P}/configs/main.yaml --stage select",
         cpu_gb=16, gpu_gb=30, est_hours=2.0, depends_on=trains + ["q08.lens_base"], done_marker=f"{R}/main/select.DONE",
         models=[M_06, M_4B, "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B"], resumable=True,
         description="~70 checkpoints + base + Qwen3 pairs: KL to base/teacher, GSM8K, weights, fixed-frame per-layer; then KL-matched selection"),
    dict(id="q08.lens", stage="main", cmd=f"{RUN} --config {P}/configs/main.yaml --stage lens", cpu_gb=16, gpu_gb=16,
         est_hours=5.3, depends_on=["q08.eval"], done_marker=f"{R}/main/lens.DONE", models=[M_06], resumable=True,
         description="n=100 paired lens refits for the KL-matched checkpoints (8 at kappa_low, 6 at kappa_high, 1 noise B-set); Qwen3 lenses reused"),
    dict(id="q08.analyze", stage="main", cmd=f"{RUN} --config {P}/configs/main.yaml --stage analyze", cpu_gb=16,
         gpu_gb=40, est_hours=2.5, depends_on=["q08.lens"], done_marker=f"{R}/main/analyze.DONE",
         models=[M_06, M_4B, "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B"], resumable=True,
         description="Own-frame J-geometry vs base/teacher (CKA + half-sampling CIs), Procrustes, readouts, ~120 layer grafts per subject"),
    dict(id="q08.fingerprint", stage="main", cmd=f"{RUN} --config {P}/configs/main.yaml --stage fingerprint", cpu_gb=4,
         gpu_gb=0, est_hours=0.1, depends_on=["q08.analyze"], done_marker=f"{R}/main/fingerprint.DONE", models=[],
         resumable=True, description="Leave-one-seed-out fingerprint classifier + permutation test; Qwen3-0.6B/1.7B assignment and NNLS mixture"),
]
# follow-ups (not stage 1)
for arm in ("fkl", "rkl", "sft", "grpo"):
    jobs.append(dict(id=f"q08.f.seed2.{arm}", stage="followup",
                     cmd=f"{RUN} --config {P}/configs/followup_seed2.yaml --stage train --arm {arm} --seed 2",
                     cpu_gb=16, gpu_gb=36, est_hours=hours[arm], depends_on=["q08.fingerprint"],
                     done_marker=f"{R}/main/runs/{arm}_s2/DONE", models=[M_06, M_4B], resumable=True,
                     description=f"Third seed of {arm.upper()} (tighter seed band)"))
jobs.append(dict(id="q08.f.seed2.reanalyze", stage="followup",
                 cmd=" && ".join(f"{RUN} --config {P}/configs/followup_seed2.yaml --stage {s}" for s in ("eval", "select", "lens", "analyze", "fingerprint")),
                 cpu_gb=16, gpu_gb=34, est_hours=3.0, depends_on=[f"q08.f.seed2.{a}" for a in hours],
                 done_marker=f"{R}/main/fingerprint_seed2.DONE", models=[M_06, M_4B], resumable=True,
                 description="Re-run selection/lens/analysis/fingerprint with 3 seeds (writes main/fingerprint.json)"))
jobs[-1]["cmd"] += f" && touch {R}/main/fingerprint_seed2.DONE"
jobs.append(dict(id="q08.f.twophase", stage="followup",
                 cmd=" && ".join(f"{RUN} --config {P}/configs/followup_twophase.yaml --stage {s}" for s in
                                 ("data", "teacher_rollouts", "lens_base")) + " && " +
                     " && ".join(f"{RUN} --config {P}/configs/followup_twophase.yaml --stage train --arm {a} --seed {s}"
                                 for a in ("sft2fkl", "sft2rkl") for s in (0, 1)) + " && " +
                     " && ".join(f"{RUN} --config {P}/configs/followup_twophase.yaml --stage {s}" for s in
                                 ("eval", "select", "lens", "analyze", "fingerprint")),
                 cpu_gb=16, gpu_gb=36, est_hours=9.0, depends_on=["q08.fingerprint"], done_marker=f"{R}/twophase/fingerprint.DONE",
                 models=[M_06, M_4B], resumable=True,
                 description="Two-phase arms SFT->FKL and SFT->RKL (closest to the Qwen3 recipe), 2 seeds, full analysis"))
jobs.append(dict(id="q08.f.teacher8b", stage="followup",
                 cmd=f"{RUN} --config {P}/configs/followup_teacher8b.yaml --stage all", cpu_gb=16, gpu_gb=44,
                 est_hours=22.0, depends_on=["q08.fingerprint"], done_marker=f"{R}/teacher8b/ALL.DONE",
                 models=[M_06, "Qwen/Qwen3-8B"], resumable=True,
                 description="Whole Stage 1 with the Qwen3-8B teacher: are the fingerprints teacher-invariant?"))
spec = {"project": "q08_distillation_depth", "jobs": jobs}
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "..", "jobs.json"), "w") as f:
    json.dump(spec, f, indent=1)
print(sum(j["est_hours"] for j in jobs if j["stage"] == "main"), "GPU-h main")
