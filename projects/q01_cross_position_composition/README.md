# Q01: cross-position composition of J-space concepts

Does the second-order interaction between two J-lens concepts, each injected at its own
token position, compose them (rank the composed answer)? And which ops carry it: the
QK side of attention, pattern x value gating, or MLPs after transport? See
`PLAN.md` for the hypotheses, design and decision rule, and `STATUS.md` for what has been run.

## Layout

```
src/q01/tape.py         switchable nonlinear ops (exact / tangent-plane / frozen pattern; tangent and adjoint capture)
src/q01/model.py        Q3: patched Qwen3 forward with residual perturbations at (layer, position)
src/q01/interact.py     mixed partials: nested jvp (primary), Phase-1a CD, rev-over-rev, finite 2x2, route decomposition
src/q01/attribution.py  closed-form per-op / per-head / per-position attribution of c . d2z (second-order adjoint)
src/q01/directions.py   J-lens / logit-lens / Sigma-matched / isotropic directions; Sigma samples
src/q01/data.py         prompt families F1 (relation x argument), F2 (two-hop), F3 (binding)
src/q01/heads.py        J-lens OV broadcast heads from weights
src/q01/metrics.py      ranks, identification, bootstrap, Wilson, Wilcoxon, Holm
src/run.py              runner (resumable; one JSON line per (item, layer))
src/analyze.py          summaries + pre-registered decision rule -> summary.json, SUMMARY.txt
configs/                smoke.yaml, main_8b.yaml, main_1.7b.yaml, followup_4b.yaml, dryrun_cpu.yaml
tests/                  CPU pytest on tiny random-init Qwen3 (fp64 FD checks, additivity, attribution sums, e2e)
```

## Run (always from `~/mechinterp` on the Spark)

Tests (CPU, about 40 s):

    projects/_infra/cpu_run.sh 4 python -m pytest projects/q01_cross_position_composition/tests -q

CPU dry run on Qwen3-0.6B (4 F1 + 2 F2 + 2 F3 prompts x 2 layers; peak RSS 3.6 GB in a
4 GB light slot; about 40 min on 4 threads):

    HF_HUB_OFFLINE=1 projects/_infra/cpu_run.sh 4 python -u projects/q01_cross_position_composition/src/run.py \
        --config projects/q01_cross_position_composition/configs/dryrun_cpu.yaml

GPU stages (queued by the orchestrator from `jobs.json`):

| stage | command |
|---|---|
| smoke | `python -u projects/q01_cross_position_composition/src/run.py --config projects/q01_cross_position_composition/configs/smoke.yaml` |
| main (8B) | `... --config projects/q01_cross_position_composition/configs/main_8b.yaml` |
| main (1.7B) | `... --config projects/q01_cross_position_composition/configs/main_1.7b.yaml` |
| followup (4B) | `... --config projects/q01_cross_position_composition/configs/followup_4b.yaml` |

To re-analyze without rerunning (CPU):

    python projects/q01_cross_position_composition/src/analyze.py projects/q01_cross_position_composition/results/main_8b [--all-items]

## Outputs (`results/<run>/`)

- `F1.jsonl`, `F2.jsonl`, `F3.jsonl`: one row per (item, layer), holding the clean
  baseline plus, for each pair kind, ranks, identification, norms, finite-eps ranks,
  numerical checks, route shares and ranks, the frozen-pattern ratio, attribution by
  group, layer, position and top heads, and readouts.
- `heads.json`: OV gain of J-lens vectors per head; top 1% and 5% broadcast heads.
- `sigma_samples.pt`: residual samples used for the Sigma-matched controls.
- `timings.json`, `summary.json`, `SUMMARY.txt`, `DONE`.

Resuming: rerunning the same command skips (item, layer) keys already in the jsonl files.
