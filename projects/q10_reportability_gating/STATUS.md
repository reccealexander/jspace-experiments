# Q10 status: 2026-11-28

**Phase:** infrastructure complete and CPU-tested. No GPU job has run yet.

## Built

| file | what |
|---|---|
| `src/q10/data.py` | Stimuli: 48 single-token concepts from a deterministic filter, 100 baseline words, 12 one-word questions, gaslight templates, the train/held-out split and distractors. |
| `src/q10/lensops.py` | W_c·J readout spectrum. Rank rules: int, fraction of d, `pr`, `eNN`. Sparse (NN-OMP k, span projection) and subspace J/non-J decompositions. Norm-matched, layer-coherent random controls. Slot J-energy and token-rank metrics. |
| `src/q10/inject.py` | One hook per block doing inject, then ablate, then record. Injection is per-row and clamped (or additive), applied to prompt positions on full passes only (prefill or teacher-forced), never on decode steps. Also J-ablation from a position onward. |
| `src/q10/prompts.py` | Report-first, answer-first and source3 prompts (chat template, thinking off, prefilled first key). Teacher-forced layouts with named slots. Left/right padding. |
| `src/q10/scoring.py` | Deterministic scorers: JSON regex parse, folded exact match, P(yes)−P(no), 48-way and 10-way forced choice, vocabulary rank, steer score, P(A/B/C), KL. |
| `src/q10/harness.py` | Per (concept, question) loop. 29 rows (sham, full, and per definition J/nonJ/randJ/randNonJ × doses). Report-first, answer-first with text_only and state_only transplants, source3, gaslight, J-ablation, displacement audit, slot J-energy under any number of lenses. Resumable JSONL. |
| `src/q10/lora.py` | Report-LoRA trainer: injection active during training, clean coordinates recomputed each step, nonJ / J / shuffled-label variants. |
| `src/q10/refit.py` | Lens refit of the LoRA-merged model with the same recipe and prompts as `lens_n100`. Checkpointed and resumable. Writes a matrix-cosine comparison. |
| `src/q10/spectrum.py` | Per-layer readout spectrum and the rank each rule picks. |
| `src/q10/analyze.py`, `stats.py` | Cell tables. Paired concept-level contrasts with bootstrap CI and sign-flip p. Concept-cluster AUROC. Self-conditioning index. KL-stratified effect matching (H1′). LoRA train/held-out splits. Cross-size scaling slope (H5). Holm. |
| `src/run.py`, `configs/make_configs.py`, `jobs.json` | Entry point. All configs come from one design (smoke = main at a smaller size). 20 jobs. |

## Tested

`projects/_infra/cpu_run.sh 4 python -m pytest projects/q10_reportability_gating/tests -q` on the Spark (CPU, light slot):

```
................                                                         [100%]
16 passed in 42.80s
```

The tests use a tiny random-init Qwen3 (6 layers, d=64) with the real Qwen3 tokenizer and a lens fitted with jlens's estimator. They cover:
- the concept filter at the main size (48 concepts, unique candidate tokens);
- question-token positions and slot layouts;
- scorers and stats;
- decomposition invariants for both definitions, random controls in or out of J, and lens-score ranking matching the lens readout;
- clamp sets the coordinate exactly, sham rows and earlier positions stay untouched, add mode compounds, decode passes are never edited;
- the ablation hook;
- **left-padded batched generation with shifted injection sites gives exactly the per-row result**;
- record layers span the band;
- **end to end through `run.py`**: the harness with every arm, then resume (no duplicate pairs), teacher-forced-only mode, spectrum, LoRA training (loss falls, and gradient reaches LoRA through the injection hook), the harness with the adapter on held-out concepts with an extra energy lens, the lens refit with comparison, and the analyze stage with the scaling slope.

`python projects/_infra/validate_jobs.py projects/q10_reportability_gating/jobs.json` gives:

```
OK projects/q10_reportability_gating/jobs.json: 20 jobs, 19.4 GPU-h in main
```

## Real-model CPU checks (Qwen3-0.6B, our lens n466; outputs in `results/cpu_spectrum_0.6b`, `results/cpu_check_0.6b`)

**Spectrum.** In window L11–L18 the PR rank is 95–184 of 1024, e50 is 36–77 and e90 is 182–385. The J share of concept-vector variance is 23–28 % (`sp16`) and 18–29 % (`subPR`).

**One full pair (silver, "capital of France").** All 29 rows, all arms, 137 records, 347 s on 4 CPU threads.

**Displacement audit.** ‖Δh‖/‖h‖ at the last window layer was 0.18 / 0.35 / 0.54 / 1.09 for ρ = 0.1 / 0.2 / 0.3 / 0.6. Clamping at 8 layers accumulates to about 1.8ρ.
- **Action taken:** the dose grid was lowered to ρ ∈ {0.05, 0.1, 0.15, 0.3}, with primary 0.15 (≈0.27‖h‖, inside the 1c regime) and 0.3 labelled nonlinear.
- That run used the old grid and is kept only as a pipeline check.

**Behaviour.**
- 0.6B produces well-formed JSON in both orders. Its generations are steered toward question content ("France", "CAPITAL"), not toward the concept.
- It says "yes" on the sham trial in answer-first, so it has false positives. That is expected at 0.6B, and its generated detection will be noisy; the teacher-forced metrics are primary there.

## Pending

- **GPU (orchestrator).**
  1. `q10.smoke`: measures s/pair. Update `est_hours` from its `run.log` and check the displacement audit at 1.7B (go/no-go 1 in PLAN §8).
  2. `q10.smoke_lora`.
  3. Then the main jobs. Their order is in `jobs.json` `depends_on`.
- **Follow-up code, not built:** the 32B teacher-forced report-first run via `scripts/streamed.py` (about 1 day), report-LoRA at 4B/8B, sampled decoding.

## Blockers / notes

- No blockers.
- `est_hours` comes from a cost model anchored on Phase 0 timings, not a GB10 measurement of this harness (risk 7 in PLAN).
- `run.py` sets `HF_HUB_OFFLINE=1` by default: every model is cached, and this avoids unauthenticated Hub metadata requests. The 0.6B CPU check predates this and did make them.
