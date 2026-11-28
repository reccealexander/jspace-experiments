# Q07 STATUS (2026-11-28)

Phase: infrastructure is complete. No GPU has been used.

## Built
- **Literature and scoop check.** Verified, not scooped; details in PLAN.md §1. Pretrained Qwen3 transcoders exist:
  - Hanna's 0.6B and 1.7B PLTs, used as external references;
  - OpenMOSS TopK transcoders and BluelightAI CLTs, noted for Stage 2.
- **`src/q07/` package** (see README.md for the layout):
  - Replay forward that can freeze attention patterns and norm scales.
  - TopK PLT and CLT with five arms: trained, frozen_dec (cov), frozen_enc (iso), soft_frozen_dec (τ = 0.8), neuron_init.
  - Multi-arm resumable trainer with AuxK, drift-from-init and neuron-feature diagnostics.
  - Shuffled on-the-fly activation buffer.
  - Replacement interface: PLT/CLT, sparsified-MLP neurons, and circuit-tracer-format external PLTs, the latter with input-convention auto-detection.
  - Fidelity metrics.
  - Minimal attribution graphs with replacement and completeness scores.
  - Node-ablation and circuit-sufficiency faithfulness.
  - J-lens random-model fits through jlens, and lens evaluation (readout KL, pass@k through `scripts/compare_lenses.py` helpers, patching cosine, own-model control).
- **`src/pipeline.py`.** One entry point; smoke and main share every step.
- **`src/summarize.py`.** Bootstrap CIs, paired sign-flip tests, Wilcoxon across layers, Welch tests on seeds.
- **Configs.** `main.yaml`. `smoke.yaml` is generated and differs only in size keys, which is tested. `followup_long.yaml` and `followup_1p7b.yaml` are generated. `cpu_mini.yaml` is an infrastructure check, not a job.
- **`jobs.json`.** 23 jobs. Validator output: `OK projects/q07_random_baselines/jobs.json: 23 jobs, 21.7 GPU-h in main`.
- **Data is prepared** (on CPU, on the Spark, 137 s):
  - `data/wt103_train_s256.npy`: 250,000 × 256 = 64M tokens;
  - `data/wt103_val_s128.npy`: 2,067 × 128.

  The `q07.data` job will find these files and only write its marker.

## Tested (CPU, `projects/_infra/cpu_run.sh 4 python -m pytest projects/q07_random_baselines/tests -q`)
```
40 passed in 17.00s
```
Coverage:
- replay == HF logits (atol 1e-4);
- the frozen replay reproduces the clean run and is linear in its leaves;
- randomisation changes every block tensor of a loaded model, keeps the embedding, is seeded, and the shuffle preserves value multisets;
- token files, the HF-hook capture (matches replay), and the buffer;
- TopK L0 ≤ k, unit decoders, arm freeze flags, neuron init equal to the neuron directions, the soft-projection cone, the cov init following Σ;
- **a trained transcoder on a tiny Qwen3 reduces FVU** (trained: < 0.6 × initial; neuron_init: < 0.9 × initial, from a much better start);
- **frozen arms are bit-identical to their init after training** while the trainable side changed (> 50% of entries), biases train, and the soft-frozen decoder stays in its cone;
- the drift report;
- resume after an interruption, and skipping a finished run;
- the CLT trains and its frozen decoders stay frozen;
- **attribution-graph conservation** (edge sums + bias = pre-activation or demeaned logit, < 2e-3 relative) for PLT, CLT and neurons;
- exact replacement → scores = 1;
- the empty replacement scores below exact, and the row budget is respected;
- influence on a hand-built chain;
- in a 1-layer model the frozen ablation prediction is exact;
- **multi-layer first-order exactness**: removing 0.1% of a node changes the logit by 0.1% × the graph's predicted effect (within 2%, Spearman > 0.95);
- partial-coverage replacements: uncovered MLP outputs become error nodes, conservation holds, and sufficiency with all features recovers 1;
- the buffer works when batch > cap;
- sufficiency with all features recovers 1 and KL 0;
- fidelity: the exact replacement gives FVU = KL = 0 and CE recovered = 1;
- jlens fit on a tiny random model, with a fingerprint guard against resuming on different weights;
- the rotated lens keeps the spectrum;
- on identity blocks, the patching cosine is 1;
- smoke and main differ only in size;
- jobs.json validates.

## Real Qwen3-0.6B CPU check

Command: `cpu_run.sh 4 python projects/q07_random_baselines/src/cpu_check.py bfloat16`. Output is in `results/cpu_check/cpu_check.json`.

| check | result |
|---|---|
| replay vs HF logits (bf16) | max abs diff 0.0 |
| loaded-checkpoint randomisation (the v5 `_init_weights` pitfall) | shuffle: at most 6.5% of entries unchanged; reinit (non-norm): at most 0.09% |
| 60-step PLT (F = 1024, layers 10 and 20, real WikiText activations) | trained FVU 1.23 → 0.77; frozen_dec 1.22 → 0.85; frozen W_dec bit-identical |
| neuron_k32 graph (T = 16, 64 rows) | 13,440 active nodes; replacement 0.18; completeness 0.82; conservation 2.4e-2 (bf16 rounding; fp32 tests give < 2e-3); 3.7 s on CPU |
| neuron_k32 full replacement | mean FVU 0.58, full KL 5.2 |

This check found two bugs, both now fixed and covered by tests:
- uncovered-layer error nodes were set to zero instead of the full MLP output;
- dense per-layer activation state used about 19 GB for the 164k Hanna arm.

It also showed influence coverage of 0.29 at 64 rows, so the main row budget was raised to 2048 and `eval_plt` went from 2.5 to 3.0 h.

## End-to-end CPU pipeline (`configs/cpu_mini.yaml`)

The real 0.6B in bf16 at toy sizes (F = 256, 2–4 steps), in a 4 GB light slot. Every step exited 0:

```
prepare_data, train_plt (5 arms), train_seeds (10), train_clt (2), eval_plt (5 arms + neuron_k32),
eval_seeds, eval_clt, eval_lens, summarize -> results/cpu_mini/SUMMARY.md
```

- `fit_lens` was not run on CPU. A 0.6B jlens fit swaps past 4 GB on CPU, so it was killed. Its code path is covered by `test_fit_random_lens_and_fingerprint_guard`, and it runs on GPU in the smoke job. `eval_lens` logged the missing random lenses and continued.
- The toy numbers are meaningless; transcoders trained for 2 steps have FVU > 1. What matters is that each arm produced fidelity, graph, ablation and sufficiency metrics, CIs and the seed tables. For example, `neuron_k32` gives replacement 0.38 and completeness 0.86 at T = 16 with 16 rows.

## Pending
- GPU: everything in jobs.json, waiting for the orchestrator. `est_hours` are FLOP-based extrapolations from the repo's lens-fit timings. The smoke run logs tok/s and ETA per arm; **update the main est_hours from it** (rule: if a PLT arm projects above 3 h, cut tokens for all arms).
- Not built:
  - OpenMOSS / BluelightAI adapters (Stage 2, different input conventions);
  - the soft-frozen τ sweep;
  - CLT frozen-encoder;
  - cascading (layer-by-layer) randomisation for the lens.

  All are follow-ups.

## Blockers
None. Hanna's 0.6B PLT (18.8 GB) arrives through the download job `q07.dl_hanna_0p6b`. If the download fails, `eval_plt` is blocked by its dependency rather than silently skipping the reference.
