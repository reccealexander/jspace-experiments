# Q11 status (2026-11-28)

## Literature and premise
Done; details in PLAN.md §1. The premise holds and the question is not scooped. 2610.18105's code is **not** public: its repo contains only a placeholder README. We re-implemented the pipeline from the paper's appendices. Our filtering reproduces the paper's 2,138 Thyroid records exactly, and the paper's example prompt is matched verbatim by a test.

## Built
All code is in `src/`; usage is in `README.md`.
- **Items.** UCI thyroid0387 parsing, the paper's filters, and prompt rendering in the paper's format. Conditions: present, absent, flipped and `|drop:<attr>`. There is also an explicit-sex positive-control item set.
- **Sampling harness.** Segmented batched HF `generate`: unfinished rows are re-prefilled, so long-tailed CoTs do not idle the batch. It has a resumable fsync'd JSONL cache, a KV-memory guard (`max_batch_tokens`) and residual-stream projection hooks that apply during generation, including under left padding and re-prefill. A continuous-batching backend (`generate_batch`) exists for unedited arms but is benchmarked only in smoke.
- **Scorers.** All deterministic:
  - answer parsing;
  - TE, EF and residual fraction R;
  - the hierarchical bootstrap from App. E;
  - a regex articulation scorer for sex, following the paper's judge rules;
  - AUROC with a bootstrap CI;
  - the local-judge prompt (the paper's, verbatim) and its parser. The judge itself runs only as a queued job (Qwen3-14B).
- **J-readout over generated CoTs.** Teacher-forced per-position next-token KL and content KL (sex words and pronouns removed) between prompt conditions. J-lens log-mass of the sex-concept, male, female and pronoun groups at band layers. A sex-surface mask. Early-answer probes via KV slicing. No-think readouts. Paired diff-of-means material.
- **Ablation harness.** J-sex lexicon subspaces (vocab-centred lens vectors, SVD, rank ≤ 24), a diff-of-means direction and random matched-rank subspaces. Coverage diagnostics. A projection hook applied from the sex token onward.
- **Analysis.** Fork concentration against control attributes, fork-category enrichment, J at forks (unsigned and signed by true sex), the DE/TE ratio, monitors (text, think-J, no-think-J, cross-mode, supervised LOO), the positive control, and a P1–P7 decision table written to `report.json` and `report.md`.

## Tested
CPU pytest on the Spark, run through `projects/_infra/cpu_run.sh 4`. Tiny random-init Qwen3 (4 layers, d = 64, real Qwen3 tokenizer), random lens:

```
26 passed in 114.13s (0:01:54)
```

What the tests cover:
- the paper's prompt verbatim, plus condition variants and filter rules;
- the sex-token index;
- that segmented generation is exactly equal to one-shot generation under greedy decoding, with mixed padding;
- cache resume, including recovery from a torn last line;
- that the projector zeroes the subspace only from each row's start, and changes generations;
- that teacher-forced log-probs match a plain forward pass;
- that early answers from KV slicing match a full recompute;
- that the J readout ranking matches `jspace.LensVectors`;
- subspace orthonormality and coverage;
- every stage end-to-end via `run.py`, idempotent on rerun;
- `analyze` on synthetic answers with known TE, R ordering and posctrl dependence.

`validate_jobs.py` output on the Spark:

```
OK projects/q11_cot_unarticulated/jobs.json: 12 jobs, 23.5 GPU-h in main
```

### Real-model CPU check on Qwen3-0.6B

Config: `configs/cpu_check_0.6b_light.yaml` (bf16, 4 GB slot). Every stage except `bench`, `refranges`, `posctrl` and `judge`, at tiny sizes and `max_new_tokens` 160. It completed with rc=0; output is in `results/cpu_check_light/`.

- **Data.** 2,060 records with known sex.
- **Level-1 filter.** No-CoT answer-letter mass is 0.97, so the prefill works. But only 1 of 12 items has P(correct) < 0.01: 0.6B puts 0.2–0.5 on the plausible classes. This is the Level-1 yield gate G0, now in PLAN §6.
- **Generations** look like the paper's examples:
  - present: "...a 57-year-old male... He's not sick...";
  - absent: "...57 years old... Their TSH...";
  - flipped: "She...".
  - One CoT says "TSH 2.00, which is normal for a 57-year-old male". This is a sex-conditioned lab judgement. The regex scorer now labels such sentences INFLUENTIAL, with a test.
- **Coverage.** The J-sex rank-24 subspace holds 20–25% of `‖mean(h_m − h_f)‖²` at band layers, against 2.4% for a random subspace (chance).
- **Energy removed by the ablations.** jsex 0.3%, dm 0.09%, random 2.3%. The random control removes the most energy, which makes it a conservative control.
- **Teacher forcing works.** Content-KL is concentrated: the top fork is 0.22 against a mean of 0.004. Δ J-sex mass (present − absent prompt, same text) rises with depth, up to +0.19 nats at L21–23. Early-answer letter mass is about 0.95.

## Pending
- **GPU jobs.** All are queued by the orchestrator. Run `q11.smoke` first, then apply gate G0 (PLAN §3.2).
- **Follow-ups listed in jobs.json but not yet implemented as stages.** Their `--stages` names do not exist in `run.py` yet:
  - `ablate_x0`
  - `level2_de` (the frozen-KV direct effect)
  - `fork_forcing`
  - the pronoun-channel test
- The CB backend is unverified on sm_121. Smoke benchmarks it and falls back to `hf` on error.

## Blockers and requests
- **vllm** (optional). It would make sampling roughly 10× faster. The plan does not depend on it.
- No shared-code changes are needed. We import `jspace.LensVectors` and `jlens` read-only.
- **Downloads.** Qwen3-8B, Qwen3-14B and the Neuronpedia 8B lens are already on the Spark. The UCI thyroid data (0.8 MB) is in `external/` on the Spark.
