# q09_subliminal_opd

This project asks which internal channel (the unembedding's vocabulary geometry,
the late layers, or the body/workspace band) carries a hidden trait under
on-policy distillation, and whether the Stifle and Corridor defenses still work
under OPD. The design is in `PLAN.md` and the current state is in `STATUS.md`.

## Layout

```
src/run.py            stage runner (blocks from a config; idempotent, resumable)
src/cpu_check.py      CPU sanity check on real Qwen3-0.6B (teacher strength + 2 OPD steps)
src/q09/common.py     config, models (untie head), chat prefix, delta IO
src/q09/data.py       prompt families, filters, preference questions, claims, marker words
src/q09/traits.py     teachers (system prompt / merged LoRA), forced-choice + sycophancy evals, sampling
src/q09/opd.py        OPD trainer: sampled_rkl / full_rkl / fkl(top-k), exclusion, freezing, penalty, resume
src/q09/localize.py   grafting, unembedding-row orthogonalisation, J-lens readouts
src/q09/defenses.py   Stifle (Gram/Woodbury, leave-one-out) and Corridor (probe + penalty)
src/q09/stats.py      paired bootstrap, ratio CI, seed tests, Holm
configs/stage1.yaml   Stage 1 (main); smoke.yaml = same + size/out_root; tiny.yaml = CPU tests
configs/followup.yaml, stage1_17b.yaml   follow-ups
jobs.json             GPU job specs (validated)
tests/                CPU pytest (tiny random-init Qwen3 with the real tokenizer)
```

## Running

All commands run from `~/mechinterp` on the Spark. GPU jobs are queued by the
orchestrator from `jobs.json`. Do not launch them by hand.

**Push the code from the Mac.** Only the code goes; results stay on the Spark.

```
rsync -a --exclude external/ --exclude results/ ~/.cache/jspace-projects/q09_subliminal_opd/ DGX:mechinterp/projects/q09_subliminal_opd/
```

**Run the tests** (CPU, about 2 min):

```
ssh DGX 'cd ~/mechinterp && projects/_infra/cpu_run.sh 4 python -m pytest projects/q09_subliminal_opd/tests -q'
```

**Validate the job specs:**

```
python projects/_infra/validate_jobs.py projects/q09_subliminal_opd/jobs.json
```

**Run the CPU sanity check** on the real 0.6B model (heavy slot, about 10 GB):

```
projects/_infra/cpu_run.sh 16 python projects/q09_subliminal_opd/src/cpu_check.py
```

### Stages, in queue order (`jobs.json`)

| job | command (`--config configs/...`) | writes |
|---|---|---|
| q09.smoke | `smoke.yaml` (all blocks) | `results/smoke/*`, `results/smoke/timing/projected_hours.json` |
| q09.A1 | `stage1.yaml --blocks screen A1` | `results/main/screen/selection.json` (animal, go/no-go), `results/main/A1/summary.json` (selected estimator) |
| q09.A2 | `stage1.yaml --blocks A2` | head-frozen, pre-orthogonalisation and masked arms |
| q09.B | `stage1.yaml --blocks screen B` | sycophancy runs |
| q09.C | `stage1.yaml --blocks C` | corridor runs and the Stifle family runs |
| q09.D | `stage1.yaml --blocks D_graft D_orth D_jspace D_stifle D_summary` | `results/main/D_summary/summary.json` (channel verdicts) |

Each OPD run writes the following to `results/<root>/<block>/<arm>_s<seed>/`:

- `metrics.json`: the trait eval, task metrics, train summary, and any pre-edit info
- `history.json`: per-step loss, RKL, valid fraction and timings
- `delta.safetensors`: θ − θ₀ in bf16
- `DONE`

Training checkpoints (`ckpt.pt`) are written every 100 steps and deleted when the
run finishes. Re-running a job skips every unit that has a `DONE` marker.

**Gates.**

- The screen writes `go` flags. Run blocks refuse to start on a no-go unless
  `force: true` is set.
- The fallback for a weak teacher is a merged-LoRA teacher. Set
  `traits.<name>.teacher_mode: lora` (optionally with
  `lora: {steps, lr, rank}` and `lora_plus_system: true`). It is built once and
  cached in `<out_root>/teachers/<name>.safetensors`.
- `loss: auto` arms read `A1/summary.json["selected_loss"]`.
