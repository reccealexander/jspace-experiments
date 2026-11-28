# Q04 status (2026-11-28)

## Built

| component | file | notes |
|---|---|---|
| Fact table | `src/q04/facts.py` | 48 countries, all single Qwen3 tokens. Cues: landmark, city, person, capital. Functions: capital, language, currency, continent. |
| Task family | `src/q04/tasks.py` | 1,788 items. Rigid pool 176 prompts; flexible pool 916 (176/250/250/240). 10 held-out countries. Eval sets: practiced 176, template 88, held-out 81, one-hop 47. |
| LoRA | `src/q04/lora.py` | Self-contained (no peft): inject, save/load, zero, merge, fp32 adapters. Reusable by Q03, Q08, Q09, Q12. |
| SFT trainer | `src/q04/train.py` | Completion-only loss, constant LR, log2 checkpoints, deterministic batches, resumable. |
| Analysis | `src/q04/analysis.py` | Accuracy and margin; J-presence; clamped swaps (J α1/α2, J with refit vectors, logit-lens, control, final-position-only J swap, all-position swap along outside-J class means); ablations (top-10 J window/band, random 10-d, country span); leave-one-cue-out probes (full / in-J / out-of-J / random complement); WikiText drift. |
| Lens drift | `src/q04/lensfit.py` | Full paired refits with an even/odd noise floor; cheap per-token VJP refit of the bridge vectors (`token_vectors`); drift metrics; freeze rule. |
| Aggregation | `src/q04/aggregate.py` | Curves, paired reference → final contrasts, two-level bootstrap, H1/H3 verdicts, frozen-lens artifact flag. |
| Entry point | `src/run.py` | Stages: tasks, gate, train, analyze, all, lensdrift, aggregate (chainable). |
| Configs | `configs/` | smoke (0.6B) and main_4b with identical keys; main_8b, main_4b_refit (follow-ups); cpu_drift_0p6b (CPU pre-test). |
| Jobs | `jobs.json` | 13 jobs. Validator: `OK ... 13 jobs, 19.2 GPU-h in main`. |

## Tested

`projects/_infra/cpu_run.sh 4 python -m pytest projects/q04_automatization/tests -q` (tiny random-init 6-layer Qwen3 with hidden 64, plus the real Qwen3 tokenizer, on CPU):

```
22 passed in 69.72s (0:01:09)
```

The tests cover:
- task invariants: no bridge or answer in the cue, disjoint splits, 1/4 capital dose in the flexible arm, swap targets with different answers, answer tokens that are never common words;
- LoRA: step 0 equals the base; merge equals unmerged; save/load/zero round-trip; only LoRA parameters train;
- SFT: loss falls, log2 checkpoints are written, a crash-and-resume run is bit-identical to an uninterrupted one;
- interventions: `ablate_topk_lite` equals `jspace.ablate_topk`; the subspace ablation; batched forward equals batch-1 forward;
- refit: `token_vectors` equals `W_eff[ids] @ J` from jlens's full estimator;
- probes: separable vs random data;
- drift metrics and the freeze rule;
- the analyzer end to end;
- the full `run.py` pipeline (`gate,all,lensdrift`, then aggregate), including idempotent re-runs.

Validation: `python projects/_infra/validate_jobs.py projects/q04_automatization/jobs.json` gives `OK projects/q04_automatization/jobs.json: 13 jobs, 19.2 GPU-h in main`.

Real-tokenizer check (Spark CPU):
- All 48 countries are single tokens.
- Mexico is excluded from the capital function (a parrot risk).
- Capital first tokens are distinct and none is a common word. Lower-case variants were removed after they were found to map " islamabad" to " is".

## CPU lens-drift pre-test (0.6B)

Config `configs/cpu_drift_0p6b.yaml` (Qwen3-0.6B, rigid arm, 256 steps × 16, LR 1e-4, CPU heavy slot). Training took 1,250 s (4.2–4.8 s per step on CPU); the run is idempotent and resumable. Results are in `results/cpu_drift_0p6b/rigid_s0/analysis/lens_n466/` (frozen lens: ours, n=466). Eval was subsampled to 30 items per set and 40 swap trials per set, so n is small.

| | step 0 (base) | step 256 |
|---|---|---|
| accuracy: practiced / held-out template / held-out countries / one-hop | 0.00 / 0.00 / 0.00 / 0.93 | 1.00 / 1.00 / 0.53 / 0.97 |
| J-swap α=2: practiced / template / held-out | no trials | 0.72 / 0.70 / 0.81 (n = 40 / 40 / 32) |
| refit-vector swap (`jrefit_a2`): practiced / held-out | — | 0.68 / 0.72 |
| logit-lens α=2 / control α=2 (practiced) | — | 0.05 / 0.00 |
| final-position-only J swap | — | 0.00 (the bridge acts through earlier positions) |
| accuracy after top-10 J-ablation (window): practiced / held-out | — | 0.85 / 0.50 (random 10-d: 1.00 / 0.94) |
| bridge probe at L24 (full / outside-J / inside-J; chance 0.02) | 0.27 / 0.26 / 0.27 | 0.77 / 0.76 / 0.61 |
| WikiText NLL / top-1 agreement with base | 2.641 / 1.00 | 2.713 / 0.865 |
| **paired bridge-vector cosine, refit(256) vs refit(0), same 4 prompts** | — | **0.988–0.993 per layer (min over countries 0.985)** |
| refit (4 prompts) vs frozen (466 prompts) cosine | 0.86–0.92 | 0.85–0.91 (this is sampling noise at n = 4) |

**What the pre-test shows:**

1. **Lens drift is small at this dose.** Paired vector cosine is ≥ 0.985, and frozen vs refit-vector swap differs by 0.04 (rule: ≤ 0.05). By the pre-registered rule the frozen lens would be kept. This is a prior only, because the 4B dose is 16× larger. The per-checkpoint `jrefit_a2` and `q04.4b.lensdrift` are the binding checks.
2. **The base model fails the format** (it outputs " the", " a", " in"). After training, the J-swap redirects the capital strongly and specifically: J 0.72 vs logit-lens 0.05 vs control 0.00. The gate therefore now falls back to a 32-step rigid checkpoint.
3. **A first hint in the H1-instance direction** (n of about 20 items, not significant): practiced items are already less J-dependent than held-out countries, both under swap (0.72 vs 0.81) and under top-10 ablation (accuracy kept 0.85 vs 0.50).
4. **Two design fixes** came out of it:
   - the non-J channel swap was final-position-only, which is uninformative because the bridge acts upstream; it now runs at all positions;
   - `ld_shift` is not target-specific, because the control swap alone gives 26 vs 36.5 for J; we now log `d_target` and `d_answer` and report J minus control.
5. **Training saturates fast** (loss 1e-4 by step 100). The realized dose ‖ΔW‖_F is now logged at every checkpoint.

## Pending (GPU, queued by the orchestrator)

- `q04.smoke`: calibrates est_hours from the logged s/step and s/checkpoint.
- `q04.gate4b`: go/no-go.
- The 6 main runs, then lensdrift and aggregate.
- est_hours are extrapolations from repo timings (4B forward 46 ms; 4B lens fit 52.6 s per prompt). The LoRA step time (0.35 s) is an assumption until the smoke run.

## Blockers and requests

- None blocking. No new packages are needed (statsmodels is absent, so the bootstrap is hand-rolled).
- No shared-code changes: `jspace` is used read-only, and `ablate_topk_lite` lives here. Suggested upstream change (optional): `jspace.ablate_topk` materializes the full `[vocab, d]` unit dictionary per layer, which is 1.5 GB at 4B and up to 12 GB with the default cache. Using `lv.vectors(layer, top_ids)` would avoid that.
