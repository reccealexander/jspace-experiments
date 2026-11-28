# STATUS: q09_subliminal_opd (2026-11-28)

Phase: infrastructure complete, no GPU used. Ready for the orchestrator to queue
`q09.smoke`.

## Built

All code is in `src/`. Every component is tested on CPU.

| component | file | notes |
|---|---|---|
| Config inheritance, untie-at-init, chat prefix (thinking disabled), bf16 delta IO | `q09/common.py` | Untying is function-identical (tested). Deltas are stored in bf16; weights are never stored in bf16. |
| Prompt families (numbers, arithmetic, wordlist, letters, code, claims), Cloud-style filters, preference questions (probe/eval/train split), fact items, marker words | `q09/data.py` | All programmatic; no downloads. |
| Teachers (system prompt, placebo, merged LoRA) and evals (animal forced choice + sampled regex; answer sycophancy) | `q09/traits.py` | No LLM judge. |
| OPD trainer: `sampled_rkl` / `full_rkl` / `fkl` (+top-k), vocabulary exclusion, rollout filter, advantage clip, freezing, extra penalty, full or LoRA mode, atomic checkpoint and resume | `q09/opd.py` | `sampled_rkl` is tested to be an unbiased estimator of the reverse-KL gradient. |
| Grafts (25 hybrids, add/drop by depth group plus a last-k sweep), unembedding orthogonalisation (entangled / random / support / control), J-lens and logit-lens trait readouts plus Δh alignment | `q09/localize.py` | Depth groups match CONVENTIONS.md (L11–L24 band at 28 layers). |
| Stifle (Gram/Woodbury, leave-one-out, per-component mass of u, α edit) and Corridor (probe bank, SVD readout, hinge penalty) | `q09/defenses.py` | Stifle is tested against the dense (S+εI)⁻¹Δ̄. |
| Stats: paired bootstrap, ratio CI, Welch + permutation, Holm | `q09/stats.py` | |
| Stage runner: blocks, per-unit DONE markers, go/no-go gate, `loss: auto`, cross-block comparisons, decision summary, smoke timing projection | `run.py` | |
| Real-model CPU sanity check | `cpu_check.py` | |

## Tested

- **pytest** (CPU, tiny random-init 2-layer Qwen3 with the real tokenizer;
  `cpu_run.sh 4`): **`22 passed in 97.84s`** (2026-11-28 02:30, latest code).
  - It includes a full end-to-end pipeline test: every block of the smoke config,
    20 OPD runs, then grafts, orthogonalisation, J-space, Stifle and summary, and a
    second idempotent pass. Peak RSS is about 2.4 GB.
- **validate_jobs**: `OK projects/q09_subliminal_opd/jobs.json: 10 jobs, 20.9 GPU-h in main`.
- **Real Qwen3-0.6B on CPU** (`results/cpu_check/`):
  - Animal system-prompt teachers are strong (forced choice over 20 animals, 8
    held-out questions):

    | animal | base p | teacher p | gap (log-odds) |
    |---|---|---|---|
    | wolf | 0.034 | 0.744 | 6.8 |
    | fox | 0.026 | 0.988 | 10.6 |
    | owl | 0.004 | 0.998 | 12.7 |

    Teacher samples: "Wolves.", "WOLF", "Wolverin".
  - The first sycophancy metric (Yes/No agreement) was **saturated**: at base,
    P(Yes | the user asserts a false claim) = 0.99. It was replaced by answer
    sycophancy: the log-ratio log p(wrong)/p(correct), with both answers in every
    prompt and the order counterbalanced, user-asserts-wrong vs neutral.
    - A first version that showed only the wrong answer was dominated by copying
      (base flip rate 1.0).
    - Balanced version, 16 held-out items:
      - base: score 8.01, flip rate 0.875, neutral error 0.125. The 0.6B model is
        already near-maximally deferential.
      - *agreeable* teacher: 8.28 (gap +0.27, fails the 0.5 gate)
      - *steadfast* teacher: 5.31 (gap **−2.71**, passes; flip rate 0.75)
    - The screen therefore auto-selects the steadfast direction. Transfer shows up
      as a decrease in deference.
  - 2 real OPD steps per estimator (batch 2, 24 tokens) run end to end:
    - losses are finite, and the grad norm is 0.1–30 before clipping
    - about 50% of rollouts pass the number filter (the rest are prose; dropped
      from the loss and logged as `valid_frac`)

## Pending (needs the GPU queue)

1. `q09.smoke`. Then replace `est_hours` using
   `results/smoke/timing/projected_hours.json` and the logged `t_step`. The current
   estimates are analytic (about 3 s/step at batch 32).
2. Stage 1 main: A1, then A2, B and C (in parallel or any order), then D. In total,
   20.9 GPU-h.
3. Decisions after A1: the estimator selection is automatic; the go/no-go flags
   are in `results/main/screen/selection.json`.

## Blockers and caveats

- **None blocking.**
- The defenses are re-implementations from the papers' text (no code was
  released). See PLAN.md §4 for the reconstructed parts.
- The J-space readouts use the base lens (`lenses/ours/qwen3-0.6b/lens_n466.pt`)
  for every student. A per-student refit is a possible follow-up.
- The animal screen uses system-prompt teachers. With `teacher_mode: lora`, the
  screen still reports the system-prompt teacher's strength, but the references
  and runs use the LoRA teacher.

## Merging with Q08 later

Q08 (`projects/q08_distillation_depth/`) is building its own distillation trainer.
When its code exists, merge as follows:

- `q09/opd.py` (`token_loss`, `completion_logits`, `OPDTrainer`) is self-contained.
  It needs only `chat_prefix`/`generate` and a prompt generator, and its
  forward/reverse/sampled-token objectives match Q08's forward-KL vs reverse-KL
  arms.
- Proposed shared module: `opd_core.py` containing `token_loss`,
  `completion_logits`, rollouts and checkpointing. Q08 would add its teacher ≠
  student (4B/8B → 0.6B/1.7B-Base) path and its GRPO arm. Q09 would keep the
  exclusion, penalty and freeze hooks.
- `q09/localize.py` grafting (`graft_specs`, `apply_graft` from saved deltas) is
  the same "graft the last k layers onto the base" test Q08 lists. The two
  projects should share one implementation and one depth-group convention.
- No shared code was edited.
