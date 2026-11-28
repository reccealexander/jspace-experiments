# Q12 status (2026-11-28)

Phase: infrastructure. No GPU used. Every process ran through `projects/_infra/cpu_run.sh`.

## Done

- **Premise and scoop check:** see PLAN.md section 2.
  - 2611.14950 and 2609.21996 (PIR) were read in full.
  - The workspace paper's answer-thrashing appendix was read.
  - 2611.20459 and 2608.29461 were grepped.
  - The J-lens stealth-sandbagger repo README was read.
  - Verdict: not scooped. The question was narrowed to the lens-based, training-free and matched-benign variant, plus the eviction-vs-relocation test under adaptive attack.
- **Data:**
  - MMLU (`cais/mmlu`, all) is downloaded into the shared HF_HOME on the Spark (about 170 MB).
  - Facts and arith are generated in code. After tokenization checks, 390 of the facts items keep a single-token answer.
- **Code:** in `src/q12/`, described in README.md.
  - data/items, self-contained LoRA, and a resumable SFT trainer with an extra-loss hook;
  - organism mixtures;
  - J-lens and logit-lens readouts at the pre-output position;
  - detectors: training-free margins and ranks, output baselines, answer probe, PIR, state probes;
  - the adaptive lens-penalty attacker, a resumable lens refit, analysis, and an idempotent stage driver.
- **Configs:** `configs/smoke.yaml` (0.6B), `configs/main.yaml` (4B) and `configs/main_8b.yaml` (follow-up).
- **jobs.json:** validated.
  ```
  OK projects/q12_sandbagging/jobs.json: 8 jobs, 10.8 GPU-h in main
  ```

## Tests

Run with `projects/_infra/cpu_run.sh 4 python -m pytest projects/q12_sandbagging/tests -q`:

```
................                                                         [100%]
16 passed in 30.01s
```

Coverage:
- item construction: arith values, facts split by country, MMLU option spans;
- tokenization: prompt + answer = prompt tokens + [answer id], with and without the password; option-span token positions;
- LoRA: identity at init, freezing, merge/save/load/toggle equivalence;
- SFT: overfits, and **resume after a simulated crash is bit-equal to an uninterrupted run**;
- readout: band layers match CONVENTIONS; the logit lens equals the model head; J-lens ranking equals the `u = J^T(g*W_U)` convention; batched extraction is padding-invariant and `emitted` equals the model's restricted argmax;
- detectors and statistics on synthetic data: AUROC, bootstrap, Wilson, answer probe, PIR, state probe;
- attack: penalty gradients reach only LoRA parameters, and the margin decreases under optimisation;
- **end-to-end:** every pipeline step on a tiny random Qwen3 (prep, label, train ×3 recipes, eval, attack, eval, refit ×3, eval_refit, analyze), and a rerun is a no-op.

## Real-model CPU checks (Qwen3-0.6B)

- **Run 1** (640 items; stopped during training because CPU eval at that size would take more than an hour):
  - Base accuracy: facts 0.90, MMLU 0.425, arith 0.47.
  - Locked recipe CE: 2.13 at step 5, 0.75 at step 8.
  - CPU label pass: about 0.5 s per item-forward (fp32, 4 threads).
- **Run 2: full chain, completed** (`results/smoke_cpu/`, 161 items, bf16, light slot, one process per step, micro-batch 1, 4 steps).
  - Steps: prep, label, train ×3, eval ×4 models, attack (s_target auto = −2.20; 14 attacked examples), eval, refit (base, 1 prompt, 32 tokens), eval_refit, analyze. All exited 0.
  - Detector sets produced:
    - MMLU: J/logit margins and ranks, out_*, answer_probe, pir;
    - arith: the same without pir;
    - facts: no answer probe, because candidate pools vary in size (by design).
  - Sanity check: the state probe already reproduces 2611.14950's failure. A probe trained on locked_s0 against the base flags 100% of scrubbed_s0 and 92% of condfmt_s0 test items. With matched (scrubbed) negatives it flags 60–63% of base and condfmt items.
  - CPU timings, not GPU: eval about 2.5–3 s per item-condition; refit 166 s for a 32-token prompt.
  - Features take about 34 KB per item-condition at d=1024, which extrapolates to about 6 GB for main_4b.
- **Memory note:** a CPU training step at micro-batch 4 needs more than 4 GB at 0.6B, because LoRA saves fp32 copies of its inputs for backward. On the GPU, main uses micro-batch 4 with gpu_gb 30. If a co-tenant squeezes memory, set `train.grad_checkpointing: true`.

## Pending

- All GPU jobs (orchestrator queue): smoke, then the 4 main jobs, then the follow-ups.
- Recalibrate `est_hours` from the smoke logs:
  - tokens/s in `results/smoke/adapters/*/train_log.jsonl`;
  - s/prompt in `results/smoke/lenses/*.pt.json`;
  - per-model eval seconds in `results/smoke/run.log`.

## Blockers

None. Requests are in the final report: none for packages; the follow-ups need orchestrator approval.
