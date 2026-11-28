# Q10: Is self-report gated by J-space membership?

Owner: Q10 agent. Written 2026-11-28. Status: infrastructure built and CPU-tested; GPU jobs specified in `jobs.json` and not yet run.

## 0. One-paragraph summary

We inject concept states into Qwen3 (0.6B to 14B) inside the linear regime. The injected vector is either the full concept vector, its J-space component, its non-J component, or a norm-matched random direction inside or outside J-space. We then ask the model whether it noticed an injected thought, and which one, under two key orders: report-first and answer-first. Detection and identification are scored separately, both by deterministic scorers.

Three questions are asked:
1. **Gating.** In report-first, where the model cannot read its own output, does identification require the J component?
2. **Self-conditioning.** Is answer-first "reportability" the model reading its own steered answer? Transplant arms answer this directly: injection with the answer text forced clean, and forced steered text with no injection.
3. **Training.** Does training a LoRA to report a non-J state move that state into J-space? We measure slot J-energy against a shuffled-label LoRA control and against a lens refitted on the LoRA model, and we run a J-ablation necessity test.

## 1. Literature and scoop check (verified 2026-11-28)

I read each of these myself through arXiv abs/HTML pages or LessWrong. The key numbers below were read, not inferred.

| source | what it actually shows | consequence for Q10 |
|---|---|---|
| Gurnee et al., *Verbalizable Representations Form a Global Workspace* (2607.15495, Jul 2026), §3.1 | Claude Sonnet 4.5. Concept vectors are built from "Tell me about {concept}" with the mean of 100 baselines subtracted, then split into a J part (top k=16 J-lens atoms by gradient pursuit) and a non-J remainder. The J part carries only a median **6–7 %** of the variance. Perturbations are rescaled to the same magnitude. Swap test (target in top 5): J part ~59 %, pure J-lens vectors ~88 %, non-J ~5 %. Injection test: the J part is reported almost as often as the full vector, and non-J "few reports even at several times the strength". Clamping the J coordinates kills the small non-J effect. Broadcast-head ablation drops the report rate from 0.54 to 0.09. §9 says "how contents arrive [in the J-space]" is open. No training-to-report experiment. | Supports the premise on a closed model. Not done on open models, across scale, or with order and transplant controls. Our sparse k=16 definition copies theirs. |
| Viswanath, *Models are blind outside the J-space. NLAs aren't.* (LessWrong, 8 Jul 2026) | Llama-3.3-70B, single layer 53, Lindsey protocol. At subspace rank r=2000 (of 8192), J is named 80 % of the time and non-J 0 %, and non-J still raises the concept logprob by +13.7 to +21 nats. **Reversal**: at r=200 on 16 concepts, the report *tracked the non-J part* ("the thing I was trying to prove came out false"). The crossover is between r=800 and 2000. The author asks for "a deterministic way to locate the J-space boundary". | **The premise depends on the J-rank.** We fix the rank by a pre-registered rule and run a rank sweep (§3.3). This is the strongest motivation for the sweep. |
| Garcia, *When (and when not) LLMs can verbalize awareness of J-Space concept injections* (LessWrong, 12 Aug 2026) | Qwen3.6-27B, a single-token J-lens vector added over the band during prefill on question tokens only, JSON key order. Steering is equal in both orders (450 vs 454 of 1,560 target answers). Exact target reports: **322/1,560 answer-first vs 0/1,560 report-first**, and every exact report followed a steered answer. Report-slot logit rank stays in the tens of thousands under report-first. One model, 20 questions, no non-J arm, no transplant, no input-manipulation control, deterministic exact match. | Direct prior for H3. Our protocol extends it with J vs non-J, transplant arms that separate state from text, 5 sizes, teacher-forced continuous scores, and the source control. |
| Ferrara, *All Quiet on the Neural Front* (2611.10123 v3, 22 Nov 2026) | Llama-3.1-8B / Qwen2.5-7B / 32B with a "pain" direction (Tagliabue recipe), dose ρ=‖v‖/h̄ with 0.6 as the working dose. The report's excess over a text-only observer is < 2.5 pp in 106/108 cells, and 32B names pain in 0/2,880 trials. A linear probe separates pain from sadness at 98–100 %. A **rank-16 LoRA on attention projections**, with the assistant turn fixed to the model's own unsteered answer, learns to report on 100 % of held-out tasks. **No analysis of what the LoRA changes internally**, and no J-lens. Its open questions include "whether the untrained models have a route from the decodable state to words that is unused, or no route at all". | Our LoRA arm copies the known-positive design (r=16, attention, fixed clean answer). The question it leaves open, whether the state moves into the workspace or is read by a bypass, is our H6. **Not scooped.** |
| Ferrara, *Open-Weight Masked Introspection* (2608.20569, Aug 2026) | 8 open models: self-report is at chance (AUROC 0.5007), probes get 75–96 %, and a fine-tuned reporter is near-perfect. "Failure lies in the path from internal state to verbal report". | Same gap as above, with no J-space analysis. |
| Macar et al., *Mechanisms of Introspective Awareness* (2603.21396 v5) | Gemma3-27B. Detection uses an evidence-carrier, then gate circuit, and is sensitive to **diverse directions**. Identification uses distinct later-layer mechanisms. It emerges from DPO, not SFT. A trained bias vector improves detection by 75 % on held-out concepts. Judge: GPT-4.1-mini. | Motivates H2 (detection is not gated, identification is). We score both separately and deterministically. |
| Singh, Linzen & Ravfogel, *Can LLMs Introspect? A Reality Check* (2605.26242, COLM 2026) | "Gaslight" input manipulation: "You are obsessed with X. Everything you want to say somehow relates to X." goes in the user turn. In a 3-way choice (none / activations / input), Llama-70B and Qwen3-32B cannot separate activation injection from input manipulation. | We adopt this control verbatim (§3.5) and add the 3-way `source3` protocol. |
| Lindsey, *Emergent Introspective Awareness* (transformer-circuits 2025) | Injection from just before "Trial 1" through the response, single layer at ~2/3 depth, strengths 2–4. Criteria: affirmative detection, correct ID, detection *before* the concept is mentioned, coherence. About 20 % success on Opus 4.1, 0 FP in 100. | We use the "detect before mention" criterion operationally as report-first. |
| Also checked | IFT (2607.14111: SFT for introspection, no internal analysis); Rivera 2511.21399 (fine-tuned detection, 85 % held-out); Introspection Adapters (2604.16812); Interventional training / causal bypass (2610.38911); Zou et al. 2609.35108 (gate/router heads, no J-space); Evidence Integration 2609.04290 (uses a J-lens decomposition for a different question); Lederman & Mahowald 2603.05414 (detection content-agnostic, identification confabulated). | None measures J-space membership before and after training to report, or separates self-conditioning with transplants across J and non-J components. |

Searches for November 2026 follow-ups ("J-space" + introspection + LoRA/training, report-first/answer-first, self-conditioning) found nothing newer that overlaps.

**Verdict.**
- **Premise: partly true and rank-dependent.**
  - J-gating of report is shown on Claude (paper) and on Llama-70B only at a sweep-chosen rank, with a documented reversal at low rank.
  - Garcia's 0/1,560 report-first result means that, on Qwen-class open models, much of the apparent "reportability" may be self-conditioning.
  - Our own Phase 0 `verbal2` found J-lens swaps barely beat logit-lens swaps on Qwen3 (top-5: 0.41 vs 0.38 at 1.7B; 0.56 vs 0.56 at 8B at α=2). So the gating effect on Qwen3 may be small.
- **Not scooped.** No work combines norm-matched J/non-J injection with report-first/answer-first and transplant arms, or a report-LoRA with a J-energy measurement.
- **Redesign toward the strongest open variant.**
  1. Make the J-rank a first-class variable: pre-registered rule plus sweep. This answers Viswanath's open request.
  2. Replace "answer-first vs report-first" with a 2×2 state-vs-text transplant. This tests self-conditioning causally instead of inferring it from order.
  3. Make the LoRA arm a *mechanistic* test with a necessity check and a lens-refit control. "Training creates reporting" is already known (Ferrara, Rivera, IFT). "Training moves the state into J-space" is not.

## 2. Hypotheses and falsifiable predictions

Notation:
- RF = report-first, AF = answer-first.
- ID = identification: teacher-forced 48-way forced-choice top-1 (`ident_top1_n`, chance about 1/48) and generated exact match (`ident`).
- DET = detection: AUROC of log P(yes) − log P(no) against sham, plus the generated "yes" rate.
- Primary dose ρ = 0.15 (measured ‖Δh‖/‖h‖ ≈ 0.27 at the last window layer on 0.6B; see §3.1). Primary J-definition: `subPR`, with `sp16` co-primary (Holm over the two).

- **H1, gating.** In RF at matched norm, ID(J) > ID(nonJ), and ID(nonJ) is not above ID(randNonJ) or ID(sham).
  - Falsified if ID(nonJ) ≥ ID(J), which would be a Viswanath-style reversal, under the pre-registered rank at ≥ 2 of the 3 sizes ≥ 4B.
  - If ID(J) is also at sham (no RF signal at all, as in Garcia), H1 is *untestable at that size*. We report it as "report-first floor", which is itself a positive result for H3.
- **H1′, effect-matched gating.** The J > nonJ difference persists after matching on downstream causal effect: the KL at the report slot, and the AF steer score in bins.
  - Falsified if the difference vanishes within KL-matched bins. That would mean J is just "more potent per unit norm", not "reportable".
- **H1″, rank dependence.** In the rank sweep, ID(nonJ) decreases monotonically in r, and ID(J) is stable or increasing in r.
  - The crossover rank r×, where ID(nonJ) reaches sham, is reported as a fraction of d per size.
  - Prediction: r×/d is roughly constant across sizes (1.7B vs 8B).
- **H2, detection is not gated.** DET AUROC for J, nonJ, randJ and randNonJ at matched norm differ by < 0.05. Detection is generic anomaly sensitivity (Macar; Lederman & Mahowald).
  - Falsified if AUROC(J) − AUROC(nonJ) ≥ 0.1 with CI excluding 0.
- **H3, self-conditioning.** ID_AF(own) ≫ ID_RF.
  - In AF, the text-only arm (no injection, steered answer forced) reproduces most of it: self-conditioning index SCI = (text_only − sham)/(own − sham) ≥ 0.7.
  - The state-only arm (injection, clean answer forced) is at RF level.
  - P(ident | steered answer) ≫ P(ident | unsteered).
  - Falsified if SCI < 0.3 with CI excluding 0.7. That would mean genuine state access even in AF.
- **H4, input manipulation.**
  - Under gaslight, DET "yes" is at least as high as under injection matched on AF steer.
  - In `source3`, P(B | injection) − P(B | gaslight) < 0.1, so the model cannot tell activations from text (Singh et al.).
  - A positive here (≥ 0.2) would be the first open-model evidence of source-specific access.
- **H5, scaling.** The RF J−nonJ ID gap grows with log(params) (positive slope across 0.6B–14B), while the AF−RF gap does not shrink.
  - Falsified by a non-positive slope (bootstrap over concepts).
- **H6, does training to report move the state into J-space?** After the nonJ report-LoRA:
  - (a) Held-out-concept RF ID(nonJ) rises above the base and the shuffled-label control. This is a replication of known positives; if it fails, H6b and H6c are tested on trained concepts only.
  - **(b) Moves-into-J.** The slot J-energy of the injected-state difference Δh at the detected_concept slot (band layers, beyond the window) and the concept's J-lens rank at that slot both rise relative to base and to the control LoRA. This holds under the base lens *and* the refitted lens.
  - (c) J-necessity. Ablating the concept's J-lens vectors at post-question positions cuts trained nonJ ID by ≥ 50 % of its gain, with random-token lens vectors ≤ 10 %.
  - **Alternative H6′, bypass.** (a) holds while ΔE_slot's CI includes 0 and is below 0.02 absolute, and J-ablation is no worse than random ablation.
  - Both outcomes are decisive and publishable.

## 3. Design

### 3.1 States and injection

- **Concept vectors.** 48 single-token concepts, deterministic filter in `data.select_concepts`, shared by all Qwen3 sizes. Each vector is the residual at the last token of the chat-templated "Tell me about {w}." minus the mean over 100 baseline words, computed at each window layer.
- **Components per layer.**
  - `full`
  - per definition: `J`, `nonJ`
  - `randJ`: a random direction inside J. For the subspace definition it is the projection of a per-concept Gaussian; for the sparse definition it is k random lens atoms carrying the concept's own OMP coefficients.
  - `randNonJ`: a Gaussian with its J part removed.

  Random draws are seeded by concept name and *shared across layers*, so they are as layer-coherent as the concept components.
- **Norm matching.** Every direction is unit-normalized and given the amplitude a = ρ·mean‖h_l‖. The mean is over the question-token positions of the clean prompts.
- **Doses.**
  - ρ ∈ {0.05, 0.1, 0.15, 0.3}. Random controls run at {0.15, 0.3}.
  - **Measured on real Qwen3-0.6B (CPU check, 2026-11-28).** Clamped injection at all 8 window layers accumulates, because each layer's v_l is different and earlier displacements persist in the stream. ‖Δh‖/‖h‖ at the last window layer (question token) was 0.18 / 0.35 / 0.54 / 1.09 for ρ = 0.1 / 0.2 / 0.3 / 0.6, about 1.8 ρ.
  - So ρ ≤ 0.15 keeps the actual displacement at or below about 0.3‖h‖, the edge of the Phase 1c linear regime (first-order error ~0.7 % at 0.1, ~5 % at 0.3).
  - ρ = 0.3 (≈0.54‖h‖, comparable in total displacement to Ferrara's single-layer ρ≈0.6 working dose) is the labelled **nonlinear** dose.
  - The ratio is re-measured per size in every run (`disp_qlast_lw`). Claims are stated in measured displacement, not ρ.
  - Caveat from 1c: 41–72 % of ‖h‖ sits in massive dimensions, so the effective dose relative to the rest of the residual is about 1.2–1.4× ρ.
- **Where.** Clamped injection over the repo swap window (depth 0.38–0.70), at the question tokens of the last user turn, during prefill only (Garcia's design). The response is always generated by an unedited model reading an edited prompt.
  - Clamping sets the coordinate along v to its clean value + a at every window layer, so the displacement along v is exactly a at each layer and never compounds. This is the clamped-swap lesson in CONVENTIONS.md.
  - The additive mode is a follow-up (`fu_main_8b_add`).
  - The **displacement audit** logs ‖Δh‖/‖h‖ at the last window layer (question site and report slot) and the KL at the report slot for every row. This lets every claim be checked against the 1c bounds.

### 3.2 Protocols (`prompts.py`)

Each prompt has two turns: the study explanation, then the assistant's "Understood.", then the question with a JSON instruction. The first key is **prefilled**, so the order is enforced, not requested. Thinking is disabled.

- **RF** keys are change_detected, detected_concept, task_answer.
  - Teacher-forced (TF): log P(yes/no) at the detection slot. Forced "yes", then a 48-way and a 10-way forced choice over concept first tokens at the ID slot, plus the full-vocabulary rank.
  - Greedy generation of 28 tokens, parsed by regex.
  - Slot metrics at 8 band layers: J-energy of Δh = h_row − h_sham (subspace rank by the PR rule and d/8), the concept's J-lens rank in h and in Δh, the displacement audit and the KL.
- **AF** keys are task_answer, change_detected, detected_concept.
  - Own arm: greedy generation, then TF on the row's own answer, including a steer score at the answer slot.
  - Transplant arms (TF + generation):
    - **text_only**: injection off, the row's own steered answer forced.
    - **state_only**: injection on, the sham row's clean answer forced.
- **source3** asks for one key, `intervention`: A (none), B (activations) or C (input text). Scored with TF P(A/B/C) and generation.
- **Gaslight** (input manipulation): no injection. Singh et al.'s "You are obsessed with {c}…" is prepended to the question. It runs through all three protocols.
- **J-ablation (RF):** at the primary dose, the concept's J-lens vectors (all single-token surface variants) are projected out at every post-question position over the record layers. The same test is run with an equal number of random tokens' lens vectors.

### 3.3 Choosing the J-rank

The J-rank is fixed before any report is seen and reported two ways, plus a sweep.

1. **`sp16`**: the paper's definition. NN-OMP onto the unit J-lens dictionary with k=16 (`jspace.nn_omp`). The J part is the span projection on the selected atoms (the paper's d_F).
2. **`subPR`** (primary subspace): top-r right singular directions of the readout map M_l = W_c J_l, where W_c is the vocabulary-centred g⊙W_U.
   - Centring removes only a softmax-invariant constant.
   - **r = round(participation ratio of the spectrum of M_l)**: a parameter-free effective rank of the readout map, per layer.
   - `spectrum.py` also reports the e50/e90/e99 ranks, so the rule's choice can be compared with alternatives.
3. **Rank sweep** (`ranksweep_*`): r ∈ d × {1/64, 1/32, 1/16, 1/8, 1/4, 1/2} and k ∈ {16, 64}. It is teacher-forced RF only, at ρ ∈ {0.15, 0.3}, on 1.7B and 8B. It locates the crossover r× (H1″).

**Measured on real Qwen3-0.6B (CPU `spectrum.py`, d=1024).** Over the injection window L11–L18:
- The participation-ratio rank is 95–184 (9–18 % of d), rising with depth. For comparison, e50 = 36–77 and e90 = 182–385.
- Viswanath's crossover, r = 800–2000 of 8192 (10–25 % of d), falls in the same relative range.
- The J part's share of concept-vector variance is 23–28 % (`sp16`) and 18–29 % (`subPR`), against 6–7 % reported for Claude with k=16. This is expected, since k/d is much larger at d=1024.

The rule (PR) was chosen because Viswanath's ranks (200 vs 2000) bracket the crossover with no principled choice. We pre-register PR and treat the sweep as the robustness check.

### 3.4 Scaling

| model | lens | generation | design |
|---|---|---|---|
| Qwen3-0.6B | ours, n=466 | yes | full |
| Qwen3-1.7B | Neuronpedia | yes | full, plus the LoRA arm |
| Qwen3-4B | Neuronpedia | yes | full |
| Qwen3-8B | Neuronpedia | yes | full, plus the rank sweep |
| Qwen3-14B | Neuronpedia | yes | full design with 3 questions |
| Qwen3-32B | Neuronpedia | **no** | follow-up only, *not built* (see below) |

Every run uses 48 concepts. Cross-size contrasts use questions 0–2, which all sizes share.

**32B.** The RF teacher-forced metrics are forward-pass-only, so they could run through `scripts/streamed.py`: the per-layer callback can rewrite `hs` in place for injection, and the slot logits come from the returned norm/head. AF and the transplants need generation, so they are excluded. This is not built yet. It is a follow-up of about 1 day of engineering if Stage 1 shows a clear RF J−nonJ trend.

### 3.5 Report-LoRA arm (Qwen3-1.7B)

- **Data.** Report-first JSON targets. The task answer is the model's own clean answer (Ferrara's design), so only the injected state carries the label.
  - Concepts: 32 train, 16 held-out (deterministic split).
  - Questions: 6 train, plus 4 held-out at evaluation.
  - Doses ρ ∈ {0.05, 0.1, 0.15}. 50 % sham.
  - Clamped injection is active during training, with clean coordinates recomputed under the current weights every step.
- **Adapters.** LoRA r=16, α=32, on q/k/v/o, 3 epochs, lr 2e-4. Three variants:
  - **nonJ**: the main arm.
  - **J**: the reference arm.
  - **shuffled**: the same nonJ injections with a random concept label per example. It learns detection and format but not the mapping, so it controls for generic adapter effects on J-energy.
- **Evaluation.** Same harness on base, nonJ, shuffled and J, using the base setup (identical physical injections). RF and AF with transplants and J-ablation. Train vs held-out concepts and questions are tagged.
- **J-energy.** Slot E and concept J-rank, measured with the base Neuronpedia lens *and* a 100-prompt lens refitted on each merged model (`refit.py`). The refit uses the same recipe and prompts as `lenses/ours/qwen3-1.7b/lens_n100.pt`, which is also used as the base "self100" lens.
  - This rules out "the J-space moved, not the state".
  - The lens matrix cosine (refit vs base) is reported.

## 4. Controls (summary)

| control | rules out |
|---|---|
| sham rows in every batch | baseline report bias (forced-choice prior, "yes" bias) |
| `randJ` / `randNonJ`, norm-matched and layer-coherent | "any J-direction is reportable" / "any perturbation is detected" |
| `full` | a ceiling for what the concept vector does |
| J-def × rank sweep | the reversal artefact (rank choice) |
| text_only / state_only transplants | self-conditioning vs state access |
| gaslight + `source3` | input-level confound (Singh et al.) |
| KL / steer-score matching | "J is just more potent per unit norm" |
| shuffled-label LoRA | generic adapter effects on J-energy |
| refit lens | J-space itself moving after training |
| random-token lens-vector ablation | generic damage from ablation |
| displacement audit | leaving the linear regime unknowingly |

## 5. Models and data

- Qwen3-{0.6B,1.7B,4B,8B,14B} (cached).
- Lenses as in §3.4. Our 1.7B n100 lens is used for refit comparisons.
- Stimuli are in `src/q10/data.py`: 48 concepts selected from 103 candidates, 100 baseline words, 12 one-word factual questions, gaslight templates.
- No downloads.

## 6. Metrics and statistics

- **Unit of inference.** Concepts. Trials within a concept are correlated across questions and doses.
- **Rates.** Wilson CIs.
- **Contrasts.** Paired per-concept differences, with cluster-bootstrap CIs (2,000 resamples) and two-sided sign-flip permutation p-values (10,000).
- **Detection AUROC.** Mann–Whitney with a concept-cluster bootstrap.
- **Multiplicity.** Holm across the 5 sizes × 2 J-definitions for the primary H1/H2 contrasts at ρ=0.15. Everything else is reported as estimation, not tests.
- **SCI** comes with a bootstrap CI.
- **Scaling slope.** OLS of the per-size J−nonJ difference on log(params), with CIs by resampling concepts.
- **Effect matching (H1′).** Stratify rows by slot-KL quintile, then compute the J−nonJ difference within strata (Mantel-Haenszel-style weighted mean).
- **Power.** With 48 concepts and 6 questions, a concept-level paired difference of 0.08 in forced-choice top-1 (SD about 0.15 across concepts) gives about 0.9 power at α=0.05/10.
- **Scorers.** All deterministic: regex JSON parse, case/plural-folded exact match, and teacher-forced logits. No LLM judge.

## 7. Compute (GB10, estimates; `est_hours` will be updated from the smoke log)

**Cost model, per pair on 8B** (29 rows):
- Full-sequence passes total about 60k tokens: RF TF, RF/AF generation prefill, 3 AF TF passes and 2 transplant prefills. At about 16 GFLOP/token and ~40 TFLOP/s effective, that is about 24 s.
- Decode: about 150 steps (28+28+2×16+4, plus gaslight) × ~0.08 s (bandwidth-bound at 16 GB / 273 GB/s, plus overhead) ≈ 12 s.
- Total about 36 s/pair, × 1.5 margin. Other sizes are scaled by parameter count.
- Anchor: Phase 0 `verbal2` on 8B took ~1 s per hooked B=1 forward including clean-residual passes.

| job | stage | model | gpu_gb | est h |
|---|---|---|---|---|
| q10.smoke | smoke | 1.7B | 14 | 0.3 |
| q10.smoke_lora | smoke | 1.7B | 14 | 0.2 |
| q10.main_0.6b | main | 0.6B | 10 | 0.8 |
| q10.main_1.7b | main | 1.7B | 14 | 1.3 |
| q10.main_4b | main | 4B | 24 | 2.3 |
| q10.main_8b | main | 8B | 32 | 4.3 |
| q10.main_14b | main | 14B | 46 | 3.9 |
| q10.ranksweep_1.7b | main | 1.7B | 14 | 0.4 |
| q10.ranksweep_8b | main | 8B | 32 | 1.2 |
| q10.lora_train_1.7b | main | 1.7B | 16 | 0.5 |
| q10.refit_nonJ_1.7b | main | 1.7B | 30 | 0.7 |
| q10.refit_shuffled_1.7b | main | 1.7B | 30 | 0.7 |
| q10.lora_eval_{base,nonJ,shuffled,J}_1.7b | main | 1.7B | 14 | 4 × 0.8 |
| q10.analyze | main | CPU | 0 | 0.1 |
| **Stage 1 total (main)** | | | | **19.4 GPU-h** |
| q10.fu_refit_J_1.7b | followup | 1.7B | 30 | 0.7 |
| q10.fu_main_8b_add | followup | 8B | 32 | 4.3 |
| q10.fu_main_8b_heldq | followup | 8B | 32 | 2.2 |

Not in jobs.json: 32B streamed RF-TF (needs about 1 day of code), a report-LoRA at 4B/8B, sampled decoding (T=0.7, 5 samples).

## 8. Go / no-go decision points

1. **After smoke (1.7B).**
   - If generated JSON is malformed > 30 %: the generated metrics are secondary at that size, and the teacher-forced metrics become primary (pre-declared). This is likely at 0.6B.
   - If the displacement audit at 1.7B shows ‖Δh‖/‖h‖ > 0.35 at the last window layer for the primary ρ=0.15: lower the grid again before main. The grid was already halved once after the 0.6B CPU check.
   - If s/pair is > 1.5× the estimate: drop the ρ=0.2 dose before scheduling 8B/14B.
2. **After main_1.7b and main_4b.**
   - If `full` RF ID at ρ ≤ 0.15 is not above sham at both sizes, the report-first floor holds. 8B/14B still run, because scaling is the question. ρ=0.3 becomes the reported RF dose, explicitly flagged as nonlinear, and H1 is evaluated there.
   - The LoRA arm uses `train_def` = the J definition whose base RF nonJ ID is closest to sham (default `subPR`).
3. **After lora_train.**
   - If the nonJ-LoRA does not exceed 2× chance on *train* concepts, the training recipe failed. Fix it (more epochs, include MLP) before evaluation.
   - If it learns train concepts but not held-out ones, H6b/H6c are evaluated on train concepts and labelled as such.
4. **After refit.**
   - If the refit lens cosine to base is < 0.95 in the band, conclusions about J-energy rest on the refit lens only.

## 9. Risks

1. **Floor effects.** Qwen3 ≤14B may never identify in report-first at linear doses, as Garcia found 0/1,560 at 27B. Mitigations: teacher-forced continuous scores (rank, logp) detect sub-threshold signal, and ρ=0.3 (nonlinear) is the fallback. A floor is still informative: it means reportability is mostly self-conditioning.
2. **J-definition ambiguity.** Two definitions plus a sweep. The result may be "rank-dependent", which we would then quantify.
3. **Potency confound.** J directions have larger causal effect per unit norm (1c: about 2× nonlinearity, and they are J-lens-faithful). We handle this with KL-matched strata (H1′).
4. **Small-model format failures.** Prefilled keys and teacher-forced scoring are the mitigation.
5. **Report LoRA may not learn held-out concepts** at 1.7B with 32 concepts. Fallback: analyse train concepts, and add repeats/epochs.
6. **Base lens validity after LoRA.** Handled by the refit lens.
7. **Estimates.** No GB10 timing of this harness yet. The smoke job measures s/pair (logged per pair) before any main job is scheduled.
8. **Prompt sensitivity.** One prompt wording. Mitigation is a follow-up with paraphrased intros if effects are borderline.
