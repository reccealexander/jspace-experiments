# Q05: sharp directions

Do J-lens, SAE and CAA directions concentrate in the sharp subspace of the downstream
Jacobian/Hessian? Does that explain why they are more nonlinear than random directions (Phase 1c),
and where linearity breaks?

The design, hypotheses and compute plan are in `PLAN.md`. What is built and tested is in `STATUS.md`.

## Layout

```
src/q05/probe.py       SiteProbe: batched exact JVP (double-vjp), Gauss-Newton matvecs (Fisher F,
                       uniform G), Hessian-vector products (CE H, residual R), g2 = Hess z[v,v]
                       (exact reverse^3, and the Phase 1c finite-difference estimator), all at a site
                       (layer, positions), prompt-batched; operator() closures for the solver
krylov.py              block Lanczos (block Krylov + Rayleigh-Ritz, full reorth), Hutchinson trace
metrics.py             sharp-energy fractions, curvature share, sharp removal, Taylor errors
                       (logit- and response-relative), radii, kappa
directions.py          J-lens / logit / random (iso, Sigma-matched) / SAE / CAA (concept, behaviour)
sae.py                 Qwen-Scope TopK SAE loader (weights_only, mmap)
freeze.py              stop-gradient freezing of RMSNorm / attention probabilities / SwiGLU gate
data.py                Phase 1c prompts, layers and positions, CUDA random replay, 1c join
run_local.py           Stage A: per-context operators and direction metrics (resumable)
run_global.py          Stage B: averaged all-position operators, 2610.16084 replication, H3 swaps
analysis.py            CPU analysis: H1 tables, H2 regressions/mediation, H3 table
download.py            fetch the SAE layers
configs/               base.yaml (all settings); smoke / smoke_join_4b / smoke_sae / main_* /
                       followup_8b_base inherit it and override only model and size keys
configs/data/          concept-CAA templates, sentiment CAA pairs and neutral prompts
tests/                 CPU pytest on a tiny random-init Qwen3 (fp64)
```

## Running (from `~/mechinterp` on the Spark)

**Tests (CPU).**

```
projects/_infra/cpu_run.sh 4 python -m pytest projects/q05_sharp_directions/tests -q
```

**GPU stages.** The orchestrator queues these. The commands are in `jobs.json`.

```
python projects/q05_sharp_directions/src/q05/download.py --repo ... --layers ... --done ...  # SAE layers
python projects/q05_sharp_directions/src/q05/run_local.py  --config projects/q05_sharp_directions/configs/<cfg>.yaml
python projects/q05_sharp_directions/src/q05/run_global.py --config projects/q05_sharp_directions/configs/<cfg>.yaml [--tasks ops,replicate,swaps]
python projects/q05_sharp_directions/src/q05/analysis.py --local <dir> ... --global <dir> ... --out <json>
```

Run order:
1. `q05.download_sae`
2. `q05.smoke`, `q05.smoke_join_4b`, `q05.smoke_sae`. Check the G0 gate (PLAN §7).
3. `q05.local_4b` and `q05.global_4b`. Check the G1 gate.
4. 8B and 1.7B-Base.
5. `q05.analysis`.

**Outputs.**
- `results/local/<model>/`:
  - `ctx_pXX_tYYY_lZZ.json`: per context, the spectra plus one row per direction;
  - `ctx_*.pt`: eigenvectors in fp16;
  - `shared.pt`: covariance and CAA vectors;
  - `sae_fve_l*.json`;
  - `DONE`.
- `results/global/<model>/`: `ops_lZZ.pt`, `replicate.json`, `swaps.json`, `DONE`.

**Resuming.** Every stage skips files that already exist. Delete a file to recompute it.

**CPU dry run.** `configs/cpu_dryrun_0.6b.yaml` runs the real 0.6B model on CPU with tiny sizes. Use the heavy slot:

```
HF_HUB_OFFLINE=1 projects/_infra/cpu_run.sh 16 python projects/q05_sharp_directions/src/q05/run_local.py --config projects/q05_sharp_directions/configs/cpu_dryrun_0.6b.yaml
```
