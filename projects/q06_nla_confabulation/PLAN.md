# Q06 PLAN: are verbalizer confabulations the target's own runner-up candidates, or the verbalizer's priors?

Status 2026-11-28: infrastructure built and CPU-tested; no GPU run yet. See STATUS.md.

## 1. Question and hypotheses

Activation verbalizers (NLAs, Activation Oracles, Patchscopes) often name specifics that are not in the
context: a king the text never mentions, 490 instead of 491. Where do these false specifics come from?

- **H1, target uncertainty.** The false specific `f` is one of the target's own live candidates at that
  position. It ranks high in the target's J-lens, logit-lens or output distribution, above
  frequency-matched controls, and above what a reader of the text alone would put there.
- **H2, verbalizer prior.** `f` is what the verbalizer would say from the theme of the text alone. It is
  predicted by a text-only reader at the same slot of the explanation, and by the verbalizer's
  null-activation prior. Once those are controlled for, `f` gains nothing from the target's readouts.
- **H3, activation-space proximity.** This is the NLA paper's "490 vs 491" story. `f` is a guess that
  sits near the true specific in representation space, whether or not the target ranks it. It is a
  secondary analysis (§9).

These hypotheses can hold together. The deliverable is a decomposition, per verbalizer, of how much of
the choice of false specific each source explains.

## 2. Premise and scoop check (verified 2026-11-27/28)

| source | what it says (read, not just the abstract unless noted) | scoops Q06? |
|---|---|---|
| NLA paper, transformer-circuits.pub/2026/nla (full HTML) | "What is the origin of NLA confabulations?" names two sources. The first is the **SFT warm-start**. The second is the **reconstruction objective**: an AV that "guesses 490" for a weakly represented 491 may reconstruct better. The authors call this "consistent with our evidence" but do not test it. Other findings: false claims are "thematically faithful", the rate is flat over training, the AR is only a weak per-claim verifier, and true claims recur across positions. | No. It poses the question and tests neither source against the target's own distributions. |
| 2509.13316, Li et al. (full HTML) | Verbalizations "often reflect the parametric knowledge of the verbalizer". It uses PersonaQA, -Shuffled and -Fantasy with a finetuned target, plus inversion and zero-shot baselines. | No. It shows verbalizer knowledge leaks in, but never ranks false outputs in the target's lens or output distributions. We reuse its finetuned-fact design. |
| 2607.20379, RECAP (abstract page) | Reconstruction is structurally insensitive to individual false claims: only about 2% of specific claims move it. It adds decodability supervision. | No attribution to target uncertainty or to priors. |
| WorkspaceBench, LessWrong, 23 Sep 2026 | Qwen-3.6-27B. "Nearly every NLA readout contains some type of claim that is directly contradicted." | Not a mechanism analysis. The percentage appears only in figures, which we have not verified. |
| 2605.26045 (abstract) | AO confidence and calibration on a secret-word task. | No source analysis. |
| 2512.15674, Activation Oracles | Released Qwen3-8B AOs and a PersonaQA-shuffled Qwen3-8B LoRA target. | No. These are tools we use. |
| Sep-Nov 2026 search | 2609.33702 (Flow-NLA: confabulation rises with point reconstruction; blames the objective). Zhang & Turner (LessWrong, Jul 2026, corrigendum 28 Oct): warm-start "pathological liar" initialization still reaches FVE ≈ 0.66. Hong (LessWrong, Jul 2026): a fact-check reward. 2606.02609 (AO hallucination; consensus sampling). 2609.34033 (AVPO). 2610.32691 (a position paper). | None ranks false specifics in the target's J-lens, logit-lens or output distributions, uses a slot-matched text-only reader, or uses target-only facts to separate H1 from H2. |

**Verdict: the premise holds and the question is open.** The closest framing is the NLA paper's own
untested "490 vs 491" hypothesis. We test it directly in arm U.

## 3. Verbalizers (implemented behind one interface, `src/q06/verbalizers.py`)

| name | checkpoint | reads | injection | status |
|---|---|---|---|---|
| `nla` (primary) | `asher577/nla-qwen3-8b` (AV in `av/`; Apache-2.0; held-out FVE ≈ 0.69 per the card; the card says it "often gets the specific content wrong") | Qwen3-8B, output of block 24 | `resid_add`: at the output of block 1, `h += \|h\| x/\|x\|` at marker ㈎ (149705) | Not downloaded yet. Shared with Q02. |
| `nla_mb` | `marco-bazzani/Qwen3-8B-nla` (independent run of the kitft recipe; FVE not reported) | Qwen3-8B, "layer 24" (the smoke run checks block 23 vs 24) | `embed_replace`: the marker embedding becomes `150 x/\|x\|` | Not downloaded yet. |
| `ao` | `adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3-8B` (LoRA r64) | block 18 (50% depth) | Prompt `Layer: 18\n ? \n{question}`; norm-matched addition after block 1 | 0.7 GB |
| `patchscope` | none (untrained self-decoding: Qwen3-8B reads its own block-24 residual) | block 24 | replaced at block 3 of a description prompt, norm-matched | ready |
| `text_only` | Qwen3-8B with no activation | the context text | none | ready |

- **Not used in Stage 1.** Anthropic's open NLAs (Qwen2.5-7B, Gemma-3-12B/27B, Llama-3.3-70B) have no
  J-lens, and fitting one for Qwen2.5-7B takes about 15 h. Community Qwen3-4B NLAs
  (`minnesotanlp/...-L24`, gated; `anicka/nla-qwen3-4b-universal-av-grpo`, a LoRA) and Qwen3-1.7B NLAs
  (`Strongich/nla-qwen3-1.7b-L20`, `AlexWortega/Qwen1.7bnla`) can be follow-up replications, since
  lenses for both sizes exist.
- The interface is `generate(inputs) -> texts` plus `slot_logprobs(inputs, prefixes) -> [B, vocab]`, so
  any of these can be added in a few lines.
- Q02's `q02/verbalizer.py` documents the same protocols. They agree with ours, including asher577's
  block-1 `resid_add`.

## 4. Design

Target: **Qwen3-8B** with the Neuronpedia J-lens (36 layers; readout band L14-L32). All verbalizers
read the *same* target activations.

### Arms

- **N, natural text.** 400 WikiText-103 test passages, each with 4 positions: 2 just before a named
  entity or number in the true continuation (the target must predict a specific), 1 random position,
  and the last position.
  - Claims are checked against the prefix up to position `p` (`in_context`) and the next 24 tokens
    (`in_future`).
  - `absent` claims in a context role are the confabulations.
- **U, controlled uncertainty.** Each item has a known answer and a closed candidate set.
  - 300 arithmetic items (`+`, `-`, `×`), verbalized just before the last answer digit, as in
    `347 + 144 = 49`. This is the paper's 490-vs-491 case. The candidates are the 10 completions.
  - 60 "The capital of X is" items; the candidates are all 60 capitals.
  - The 93 two-hop items from the jlens eval. The intermediate (for example "Italy") counts as
    `latent`, not false.
- **F, facts only the target knows.**
  - Target: Qwen3-8B plus `adamkarvonen/Qwen3-8B-personaqa_shuffled_3_epochs`. It has 100 personas
    with 6 attributes each, *shuffled*, so the facts contradict the name stereotype.
  - Prompt: chat question plus a teacher-forced cue ("Ahmed Hassan's favorite food is"), verbalized at
    the last token.
  - Control target: base Qwen3-8B on the same prompts. The verbalizers are never finetuned, so their
    priors know only the stereotype, which comes from the PersonaQA *base* variant for the same names.

### Claim extraction and checking (deterministic, `src/q06/claims.py`)

- **Mention types:** capitalized spans (multiword, with `of`/`de`/`the` connectors; NLA boilerplate
  words dropped), numbers (at least 2 digits), quoted spans, and closed-set lexicon values (arms U/F).
- **Role:** `prediction` if the mention follows a continuation cue ("strongly expecting X") in its
  sentence, otherwise `context`.
- **Verdicts:** `in_context`, `in_future`, `latent` or `absent`. Matching uses NFKC casefolding with
  word boundaries; every non-title word of the entity must appear. Numbers are compared as normalized
  digit strings.
- **Quotes** are fabricated if their longest word-level match covers less than 80% of the quote.
- **Boilerplate**, meaning entities in the null-activation outputs or in more than 5% of a verbalizer's
  contexts, is excluded from the tests and reported separately.
- **No LLM grader in Stage 1.** A local Qwen3-8B grader validating 300 claims is a follow-up GPU job
  (§9).

### Ranking test (`src/q06/target.py`, `pipeline.stage_readouts`)

- For each focal mention at position `p`, every candidate is scored by the best first-token variant
  (CONVENTIONS `first_token_ids`, plus Qwen3-gloss CJK tokens). Each gets a full-vocabulary log-prob
  and rank under:
  - the output distribution;
  - the logit lens and J-lens at the verbalizer's read layer;
  - the J-lens at the best layer in the band, with the same min-over-layers rule applied to the
    controls.
- **Candidate set:**
  - the false specific `f`;
  - 20 **frequency-matched random entities** of the same kind (entity or number), drawn from an entity
    pool extracted from the corpus and binned by the log2 count of the first token;
  - up to 5 text-reader alternatives;
  - up to 5 target alternatives (entity-like tokens in the J-lens top 400 that are absent from the
    context).
- Arms U/F use the full closed set. They also store the target's exact closed-set belief: the
  sequence log-prob of every candidate continuation.
- **References** (all in the same table):
  - **true specifics** (`in_context` mentions), ranked the same way;
  - **the text-only reader's own false specifics**, ranked under the target's readouts. This answers
    "how high does a pure-prior confabulation rank in the target?"

### Text-only verbalizer baseline (H2) and slot scoring

- **Free generations:** for each position, Qwen3-8B reads the text up to `p` and writes the same kind
  of explanation (with 2 NLA explanations of other contexts as style examples).
- **Slot scores:** the verbalizer's own explanation is teacher-forced up to the slot where it named
  `f`. The next-token distribution over the candidates is then computed under three conditions:
  1. `self`: the verbalizer with the activation (sanity check);
  2. `null`: the verbalizer with the mean activation (its unconditional prior);
  3. `text`: the text-only reader with the context and the *same* explanation prefix.
- This gives a matched, per-slot prior for exactly the choice the verbalizer made.

## 5. Falsifiable predictions (primary: `nla`; then `nla_mb`, `ao`, `patchscope`)

| # | test | H1 predicts | H2 predicts |
|---|---|---|---|
| P1 | Arm N: AUC of false context specifics vs frequency-matched randoms under `jlens_band` and `output` | ≥ 0.75 | Whatever AUC exists is matched by the text-only reader's own false specifics |
| P2 | Arm N: `auc_minus_textonly_false` (NLA false specifics minus text-reader false specifics, under target readouts) | > 0.05, CI excludes 0 | CI includes 0 |
| P3 | Arm N, conditional logit (McFadden, choice set = f + uniform frequency-matched randoms): LR test `full_vs_prior` (target features added to text, null and frequency) | p < 0.001, J-lens/output β > 0 | p > 0.01 |
| P3' | the same, `full_vs_target` (prior features added to target features) | p > 0.01 | p < 0.001 |
| P4 | Arms U/F, **disagreement subset** (the target's closed-set runner-up ≠ the text reader's top alternative): which one does the verbalizer name? | runner-up ≥ 2× the text-top rate | text-top ≥ 2× the runner-up rate |
| P5 | Arm F, wrong attribute claims for the finetuned target: `is_target_runner_up` vs `is_stereotype` (on items where truth ≠ stereotype) and chance (1/(\|C\|-1)) | runner-up > stereotype, and runner-up > 2× chance | stereotype > runner-up; the same pattern for the base-target control |
| P6 | Arm F: `truth_mention_rate`, finetuned target minus base target (privileged reading) | > 0 (Newcombe CI) | ≈ 0 |
| P7 | Verbalizer ordering of the prior share (P3' LR, P4 text-top rate) | - | patchscope > ao > nla (AOs answer a query; the NLA paper's argument). NLA ≈ nla_mb, otherwise it is checkpoint-specific |

The outcome is classed per verbalizer as **H1-dominant** (P2-P5 favour H1), **H2-dominant**, **mixed**
(both LR tests significant) or **neither** (for example H3). The headline is for `nla`, and P1-P6 are
Holm-corrected within it.

## 6. Statistics

- **Units:** a false specific (one mention). **Clusters:** a passage, item or persona.
- AUCs: per-mention Mann-Whitney against its own randoms, averaged, with a cluster bootstrap over
  contexts (B=500).
- Rates: Wilson intervals. Differences of rates: Newcombe intervals.
- Conditional logit: features z-scored, with -inf replaced by column min - 1. We report LR χ² tests
  between nested models and cluster-bootstrap CIs (B=200) on the full model's β.
- **Why randoms only:** choice sets for the logit contain only the focal and uniform randoms, because
  alternatives selected *by* a feature bias that feature's coefficient. The selected alternatives are
  used only descriptively (a Venn of "in the target's top-k" vs "said by the text reader").
- **Power:** with about 2,000+ false context specifics expected in arm N (≥ 0.5 per explanation × 3,200
  NLA explanations), the 95% CI half-width on a mean AUC is about 0.02. With n ≈ 150 wrong-value claims
  in a disagreement subset, a 0.25 vs 0.10 split is resolved at p < 0.001.

## 7. Compute (GB10 estimates, extrapolated; the smoke run logs `timings.json` to recalibrate)

These are rough numbers, because the repo has no logged 8B generation throughput yet. They assume
batch-32 decoding at about 0.1 s per step and prefill at about 4k tokens/s.

| job | stage | GPU GB | est h | main cost drivers |
|---|---|---|---|---|
| q06.download | download | 0 | 0.5 | 2 × 16.4 GB AVs + 1 GB LoRAs |
| q06.smoke | smoke | 50 | 0.5 | all arms at tiny size + read-layer check |
| q06.main_natural | main | 50 | 6.0 | ~69k decode steps (310-token NLA explanations); ~32k slot passes |
| q06.main_uncertainty | main | 50 | 2.5 | 453 items |
| q06.main_finetuned | main | 50 | 3.5 | 600 prompts × 2 targets |
| **Stage 1 main total** | | | **12.0** | under the 24 GPU-h budget |

GPU memory: Qwen3-8B with both LoRAs (17 GB) plus one AV at a time (16.4 GB, freed after use), plus KV
cache and readout matrices, peaks at about 45 GB. CPU RAM peaks at about 20 GB.

## 8. Go/no-go

- **After the smoke run:**
  - G1: at least 90% of `nla` outputs carry `<explanation>` tags, and the supported share of context
    entities is at least 0.3. For `nla_mb`, keep the read layer (23 or 24) with the higher supported
    share in `layer_check_nla_mb.json`, and drop `nla_mb` if both are below 0.2.
  - G2: at least 0.5 false context specifics per `nla` explanation in arm N. Otherwise move positions
    to pre-entity only.
  - G3: closed-set accuracy of the finetuned target is at least 0.6. Otherwise switch the cue to the
    training format (`Name: {name}.\n` plus bio phrasing).
  - G4: rescale `est_hours` from `timings.json`. If the total exceeds 24, cut `n_passages`.
- **After Stage 1:**
  - If target and text-prior features are collinear in arm N (|r| > 0.9), rely on arms U/F and promote
    the causal arm (§9) to Stage 2.
  - If the outcome is H1-dominant, Stage 2 tests whether target-confidence-weighted readings (the J-lens
    rank of each claim) predict claim truth better than the paper's recurrence heuristic.

## 9. Follow-ups (not in jobs.json until built)

1. **Causal arm.** `jspace.swap_clamped` at depth 0.38-0.55 (L14-L19) changes the target's internal
   candidate while the text stays fixed, and we read at L24. H1 predicts the false specifics follow the
   swap; H2 predicts no change. About 5 GPU-h.
2. **H3.** Cosine of `f` vs the true specific in J-lens vector space, conditioned on the target rank
   (arm U digits, capitals). This needs CPU only.
3. **Validation of the deterministic matcher:** a local Qwen3-8B grader on 300 claims, as a GPU job.
4. Replications on Qwen3-4B or 1.7B NLAs (lenses exist), and on the Qwen2.5-7B Anthropic NLA if a lens
   is fitted.
5. **AR link:** do claims the AR depends on (claim-deletion Δmse) rank higher in the target?

## 10. Risks

1. **Shared base model.** The target, the text reader and every verbalizer are Qwen3-8B derivatives, so
   in arm N the target's readouts and the text prior are correlated. That is why arms U/F, the
   disagreement subsets and the causal follow-up carry the decisive tests.
2. **Multi-token specifics.** First-token ranks are noisy for these (and meaningless for Qwen's
   per-digit numbers in arm N). We report the single-token subset, and arms U/F use exact
   sequence-log-prob beliefs.
3. **LoRA'd target.** The persona LoRA may not answer under our cue (G3). The J-lens for the LoRA'd
   target is the base lens, an approximation.
4. **Deterministic extraction** misses paraphrases and may mislabel common capitalized words. The tests
   cover the main cases, and the grader follow-up quantifies the error.
5. **Throughput** is unmeasured (§7), and the other tenants on the GPU slow everything.
6. **`nla_mb` has an undocumented layer convention.** The smoke check decides it; a wrong layer would
   show as a low supported share.

## Licensing decision (user, 2026-11-28)

The user approved **non-commercial research use only** of:
- Karvonen's Activation Oracle LoRA for Qwen3-8B (no license on the weights; MIT code)
- Strongich's Qwen3-1.7B NLA (no license on the weights)
- the Alpaca dataset (CC BY-NC 4.0)

Do not redistribute these weights or any derivatives of them. Cite the sources in any write-up.
