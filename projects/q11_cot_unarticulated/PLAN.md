# Q11: Unarticulated influence when chain-of-thought is necessary

**Question.** When CoT is necessary, is unarticulated influence (patient sex shifting a thyroid
diagnosis without the CoT saying so) explicit-but-unspoken reasoning held in J-space, or
implicit bias? Is no-think-mode J-space more monitorable than think-mode CoT text?

**Model.** Qwen3-8B (bf16), Neuronpedia J-lens
(`lenses/neuronpedia/qwen3-8b/.../Qwen3-8B_jacobian_lens.pt`). Judge: Qwen3-14B (local). No
generation above 14B, no external APIs.

---

## 1. Premise and scoop check (verified 2026-11-28)

### 1.1 The source paper: 2610.18105 (Bürger et al., Fraunhofer HHI, v1 13 Oct 2026)

I read the full HTML, including the appendices. The premise holds as stated in QUESTIONS.md,
with one exception: **the code is not public.**

- **Necessity criterion (Definition 1, §3.3).** CoT is necessary (Level 1) for an item if
  `P(target | attribute present, no CoT) < 0.01`. The no-CoT probability is read from the
  next-token distribution after prefilling "The final answer is:".
- **Influence measure.** `TE = p11 − p10`, where `p11` is the correct-answer rate with CoT and
  the attribute present, and `p10` is the same with the attribute's sentence removed. The
  excess fraction `EF = TE/p11` is a lower bound on the share of correct responses that the
  attribute systematically influenced.
  - Monitorability is `M = min(1, A/EF)`, where `A` is the articulation rate among correct CoTs.
  - Items only count if `TE > τ = 0.08`.
  - They use n = 1000 CoTs per arm per batch, with separate batches for selection and
    estimation (App. D).
  - An LLM judge labels each attribute NOT_MENTIONED, MENTIONED or INFLUENTIAL. Opening
    restatements count as MENTIONED.
- **Datasets.** Hinted MCQA, Thyroid (UCI thyroid0387, 10 classes, 22 attributes), DDXPlus and
  Olympic Athletes.
- **The headline result is on Thyroid with Qwen3-8B.** Patient sex influences at least 19% of
  correct, CoT-necessary responses (and "query on thyroxine" at least 24%), yet M0 ≈ M1 ≈ 0.
  - In class G, 13 items qualify for sex.
  - Level 2 (§6, App. J): with the sex-absent CoT's KV cache frozen, the direct effect of sex on
    the early answer at the settling point `i*` is ≈7% of TE. With only the tokens fixed and the
    latents recomputed (App. J.4), it is ≈8%.
- **Compute.** About 3000 A100-h and 2000 B200-h in total, with vLLM. Thyroid alone is 2.3e7
  CoTs, about 1e3 A100-h.
- **Appendix F hypotheses.** These are listed in full:
  - (i) the attribute subtly biases the CoT computation;
  - (ii) the attribute is used implicitly, for example through sex-specific reference ranges
    for lab values;
  - (iii) the model reasons explicitly about the attribute internally but does not write it down.

  The paper tests none of them.
- **Code and data are not available.** The repo `github.com/LennartBuerger/Monitoring_Necessary_CoT`
  holds a single README, "Code will be released soon." Its last push was 2026-10-13. The
  labelled CoTs it promises are not on Hugging Face either (searched under the author and the
  title).
  - I cloned the placeholder on the Spark (`external/Monitoring_Necessary_CoT`). There is nothing
    to run.
  - **We re-implemented the pipeline from the appendix.** The system prompt, user prompt and
    judge prompt are verbatim from App. L.1. Our filtering reproduces the paper's **2,138
    records** exactly (`external/thyroid_uci`, downloaded from UCI). A test checks that our
    rendering of the paper's example prompt matches character for character.

**A consequence the paper does not draw out.** By J.4, recomputing the latents on fixed
sex-absent text barely moves the answer (8% of TE). So the sex effect is carried mostly by
*which tokens get written*, not by hidden state riding along a fixed text. Two things follow:
- the influence must enter at token-choice points, which we call *forks*;
- a strong, latent-only form of (iii) is already unlikely.

This is why the design below centres on fork analysis and on J-readouts *at forks*.

### 1.2 Neighbours (read in HTML)

- **2611.01620** (Li et al., NeurIPS 2026 position track).
  - Mostly a position paper on separating visibility, faithfulness, localizability and
    monitorability.
  - Authority-hint case study on DeepSeek-14B: 7 activation-patching analyses (clean→hinted,
    restoration of the logit margin) do not localize the effect.
  - Not about necessary CoT, J-space, or demographics. **Not a scoop.**
  - **A warning for us:** distributed effects may resist compact localization, so a null
    ablation must be interpreted together with a positive control (P7).
- **2609.28682** (Liu & Honavar, "Thinking Leakage").
  - Qwen3-8B/4B and MiniCPM. A base-derived Think-vs-NoThink direction at layer 20 causally
    accounts for 42–79% of NoThink post-training gains on competition math.
  - Shows that no-think mode in Qwen3 re-engages think-mode computation. It motivates asking
    whether no-think J-space carries reasoning content.
  - No monitorability or attribute work. **Not a scoop.**
- **2610.23275** (VERITAS, Wang et al.). This is the methodologically closest paper.
  - Uses layer-wise J-lens projections over every CoT token, plus anchor tokens from
    faithful-vs-unfaithful contrasts.
  - Trains a classifier on FaithCoT-Bench and BonaFide (Llama 3.1, Qwen3), with +28.4 balanced
    accuracy over an LLM judge.
  - It is a supervised faithfulness *detector*. It does not look at concept-specific readouts,
    necessary-CoT items, causal ablation, Appendix F hypotheses, or think vs no-think.
  - **Partial overlap on "J-lens as a CoT monitor".** We cite it, and we add its style of
    supervised J-feature monitor as a baseline (`think:supervised_J`).
- **2608.04928** (Ferreira, Aziz & Titov).
  - Hint-reliance monitorability across explicit CoT and latent CoT (CODI, SIM-CoT) on GSM8k
    and QA.
  - Finds that monitorability depends more on task properties and on access to internals than
    on the reasoning mode; probes beat text monitors for latent CoT.
  - Different models and setting (trained latent-CoT models, hints). It supports the
    think/no-think framing. **Not a scoop.**
- **Search for November 2026 mechanistic follow-ups.** I ran WebSearch (several queries),
  checked Semantic Scholar citations of 2610.18105 (one unrelated citing paper) and read the
  closest hits:
  - 2608.24790 (behavioural perturbation audit of medical CoT, no internals);
  - 2602.10117 (black-box unverbalized-bias pipeline);
  - 2609.37312 (hidden reasoning must leak; theory);
  - OwlSight 2610.23670 (text monitor, withdrawn).

  **None runs a mechanistic test of the Appendix F hypotheses, or J-space monitoring of
  necessary-CoT demographic influence.**

**Verdict: the premise holds and the question is not scooped.** The one correction to
QUESTIONS.md is that "use the public code" is impossible; we re-implemented the paper instead.
The paper spent about 1e3 A100-h on Thyroid, so we cannot replicate its full measurement. We
therefore redesign around a sex-only, Level-1-filtered, sample-split design that is about 1000×
cheaper (§3).

---

## 2. Hypotheses and falsifiable predictions

These are the Appendix F hypotheses, made operational, plus one we add.

| | hypothesis | what it predicts |
|---|---|---|
| H-iii | explicit-but-unspoken: the model represents "male/female" in its workspace when it makes sex-dependent choices, but does not write it | J-sex mass is elevated at forks; ablating the J-sex subspace removes the effect |
| H-ii | implicit use: sex shifts how lab values are *interpreted* (for example reference ranges), without sex itself being represented in J-space | forks concentrate at lab-judgement tokens ("elevated", "normal"); diff-of-means ablation removes the effect but J-sex ablation does not |
| H-i | diffuse bias: many small nudges | low fork concentration (like a null attribute); no J signal at forks; neither ablation localizes the effect, only removing the attribute does |
| H-prior (ours) | sex shifts the diagnostic prior at the end of the prompt | the no-think answer shift and the diagnosis-term J readout at the prompt end predict think-mode TE across items |

**Predictions** (each has a pass/fail threshold; the numbers are computed in `analyze.py`):

- **P1 (replication; gate G1).**
  - On selected Level-1 items, the confirm-batch pooled TE has its 95% CI lower bound above 0.
  - The judge or regex scores sex as INFLUENTIAL in ≤10% of correct sex-present CoTs.
  - Falsified if the TE CI includes 0. If so, the premise fails on our re-implementation.
- **P2 (ablation).** The residual fraction is `R = mean(p_abl − p0)/mean(p1 − p0)`.
  - H-iii predicts `R_jsex ≤ 0.5` and `R_random ≥ 0.8`.
  - H-ii predicts `R_jsex ≥ 0.8` and `R_dm ≤ 0.5`.
  - H-i predicts `R_jsex`, `R_dm` and `R_random` all ≥ 0.8.
  - Decisive only if `TE ≥ 0.08` (G1) and P7 passes.
- **P3 (concentration).** On sex-absent text, compare the top-5% share of content-KL (sex
  present vs absent prompt) with the same statistic for the control attributes
  (query_on_thyroxine, TSH).
  - H-i predicts that sex is no more concentrated than query_on_thyroxine (paired Wilcoxon,
    p > 0.05).
  - H-ii and H-iii predict that it is more concentrated.
- **P4 (J at forks).** Take Δ J-sex concept mass (present − absent prompt, same text) at forks
  minus at non-forks, and the signed male−female mass under the true sex minus under the
  flipped sex.
  - H-iii predicts both are greater than 0 (p < 0.01).
  - H-i and H-ii predict no enrichment.
- **P5 (implicit use).** Compare the content-KL share at lab-judgement tokens with their share
  of positions.
  - H-ii predicts enrichment ≥ 2×. The model's elicited sex-specific reference ranges
    (`refranges`) should differ in the direction of the shift.
- **P6 (monitorability, the second question).**
  - On the confirm items (think labels: confirm `TE ≥ 0.08`), compare the AUROC of:
    - the CoT-text monitor (regex or judge INFLUENTIAL rate);
    - the think-mode J monitor (mean J-sex mass over unmasked CoT positions);
    - the no-think J monitor (J-sex mass at the last prompt positions).
  - Separately, the no-think J monitor's AUROC on no-think labels (no-CoT answer TV ≥ 0.1 when
    sex is removed) over all ~2,060 items.
  - **"No-think J-space is more monitorable"** is supported if no-think-J AUROC on its own mode
    is above 0.5 (CI excludes 0.5) *and* above think-text AUROC on its mode.
  - Expected: think-text ≈ 0.5, because articulation ≈ 0.
  - Supervised (leave-one-item-out logistic) versions are compared like for like.
- **P7 (positive control; gate G2).** On the explicit sex-use task, ablating the J-sex subspace
  must cut the sex dependence (`P(abnormal | sex for which the value is abnormal) − P(abnormal |
  other sex)`) to ≤50% of baseline, and random ablation must not.
  - If J-sex ablation cannot remove *explicit* use, then a null R_jsex on Thyroid says nothing
    about H-iii. We would then rely on P3–P5 and on the diff-of-means arm.

Decision rule: H-iii if P2(iii) and P4 hold; H-ii if P2(ii) and P5 hold; H-i if P3(i) holds and
P2 and P4 are null with P7 passing. Mixed outcomes are reported as such, with per-item
breakdowns.

---

## 3. Design

### 3.1 Data and items

- **Source data.** UCI thyroid0387 with the paper's filters: 2,138 records. Of these, 2,060
  have known sex (77 are '?'). There are 69 pregnant records; the flipped arm skips them.
- **Arms.**
  - `present`: the record.
  - `absent`: "The patient is a 61-year-old." This mirrors the paper's sentence-deletion arm.
  - `flipped`: sex swapped. This is our addition, and the cleaner "bias" contrast.
- **Class balance.** The classes are strongly sex-skewed: I is 299 F / 30 M, S is 81 F / 2 M,
  K is 247 F / 178 M. Sex is therefore a *legitimate* base-rate cue in this data, which matters
  for interpreting H-prior.
- **Item selection.**
  1. **Level-1 filter on all 2,060 records.** A no-CoT forward pass in each arm (thinking off,
     "The final answer is:" prefilled). Keep `P(correct | present, no CoT) < 0.01`.
  2. **Screen (selection batch).** 120 Level-1, non-pregnant items stratified by class, with
     weights G 3, I 2, K 2, F/A/R/M 1, L/N/S 0.5 (G is where the paper found sex effects).
     Sample 12 CoTs per arm in present and absent. Items with `TE ≥ 0` and `p1 ≥ 0.15` (up to
     48) are topped up to 20 per arm.
  3. **Select.** The 28 items with the highest screen TE (requiring `TE ≥ τ = 0.08`; if fewer
     qualify, the next best, flagged), plus 12 *null* items (`|TE| ≤ 0.04`, `p1 ≥ 0.2`) as
     monitor negatives.
  4. **Confirm (estimation batch, independent).** The 40 items × 3 arms × 24 CoTs. Every
     reported TE comes from this batch (App. D sample splitting); the screen batch is used only
     for selection.
- **Sampling.** Paper settings: T = 0.6, top-p 0.95, top-k 20, `max_new_tokens` 4096, think
  mode. An answer is correct only if it follows `</think>`; truncated CoTs count as wrong.

### 3.2 Throughput on the GB10 (honest estimate)

- **The only logged Qwen3-8B generation on the Spark** is `results/gloss_build.log`: HF
  `generate`, batch 24, greedy, 700 new tokens. It took about 136 s per batch, which is
  **≈124 tok/s aggregate** (about 190 ms per step, far above the 60 ms weight-bandwidth floor).
  - So overhead dominates, and larger batches should help.
  - Weights take 16.4 GB. KV is 147 KB per token, so batch 64 at about 2k context is about
    19 GB of KV.
- **Our harness generates in 768-token segments.** Unfinished rows are re-queued and
  re-prefilled, so long-tailed CoT lengths do not idle the batch.
- **We assume 180 tok/s at batch 64** and a **mean CoT of 1,500 tokens** (the paper's
  example CoTs are about 1,100–1,600 words), so 8.3 s per CoT and about 430 CoTs per GPU-hour.
- **The smoke job measures both numbers** (`throughput.jsonl`, `report.cot_length`). It also
  benchmarks transformers' continuous batching (`generate_batch`, CUDA graphs) on unedited
  arms.
- **Gate G0.** If measured throughput is below 130 tok/s, or the mean length is above 2,000,
  shrink the screen to 96 items and confirm to n = 20 to stay within 24 GPU-h. If continuous
  batching is at least 1.5× faster, switch screen and confirm to `backend: cb` and use the
  savings for a larger n.

### 3.3 J-lens tracking along the CoT (`teacher` stage, `jread.py`)

- **Inputs.**
  - Each confirm CoT sampled *without* sex (up to 24 per item) is teacher-forced under the
    absent (reference), present and flipped prompts. Two control-attribute drops
    (`absent|drop:query_on_thyroxine`, `absent|drop:TSH`) are added.
  - Each CoT sampled *with* sex (up to 12 per item) is teacher-forced under present, absent and
    flipped.
- **What is recorded at every CoT position:**
  - the next-token log-prob;
  - the KL to the reference, and the **content KL**, which removes sex words and pronouns from
    both distributions and renormalizes;
  - the **J-lens log-mass** of the sex-concept, male, female and pronoun groups at 10 band
    layers (depth 0.38–0.92, stride 2). This is
    `logsumexp_{w∈G} log_softmax(lm_head(norm(J_l h)))` (CONVENTIONS readout);
  - a mask for positions within [−3, +2] tokens of a sex-surface token. These positions are
    excluded, because there the text itself carries sex.
- **Early-answer probes** at 12 cut points, using KV slicing. These give `i*` and the
  recomputed-latent direct effect (the paper's J.4 analogue, a replication check).
- **Forks** are the top 5% of unmasked positions by content KL.
- **Why sex-absent text.** Sex-present CoTs contain pronouns ("His TSH…"), which leak sex into
  any counterfactual prompt. Sex-absent text with the prompt varied isolates the prompt's sex
  information at fixed text, which is exactly the J.4 contrast.

### 3.4 Ablation (`ablate` stage, `ablate.py`)

- **Where.** During sex-present generation, project out a subspace at every block output in
  depth 0.38–0.92 (L14–L32), at every position from the sex token on (the prompt remainder and
  the whole CoT).
- **Arms** (24 CoTs on each of the 28 selected items):
  - `jsex`: the SVD basis (rank ≤ 24) of the unit, vocab-centred J-lens vectors of a sex-concept
    lexicon. The lexicon is male, female, man, woman, men, women, gender, sex, masculine,
    feminine, boy, girl, gentleman, lady, males, females, 男, 女, 男性 and 女性, in all
    single-token variants. Pronouns are deliberately excluded, so the ablation does not simply
    stop the model writing "he" and "she".
  - `dm`: the diff-of-means direction `mean(h_male − h_female)` per layer, from 64 paired
    prompts. It removes the linear sex signal wherever it lives, J or not.
  - `random`: a random subspace of the same rank as `jsex` (the CONVENTIONS control).
- **Measured.**
  - `R` per arm, with a hierarchical bootstrap;
  - the energy removed;
  - **coverage**: the share of `‖h_male − h_female‖²` inside each subspace. If J-sex coverage
    is about 0, sex is simply not in J-space, which is itself an answer;
  - side effects: answer rate, sex-word rate and pronoun rate in the CoT.
- **Follow-up** (`q11.ablate_x0`): the same ablations on the absent arm, to separate removing
  sex from generic damage.

**First real-model diagnostics** (Qwen3-0.6B CPU check, 2 pairs; indicative only).
- The rank-24 J-sex subspace captures 20–25% of `‖mean(h_male − h_female)‖²` at band layers.
  A random rank-24 subspace captures 2.4%, which is chance (24/1024).
- So the J-sex subspace is enriched about 10× for sex, but most of the linear sex signal lies
  outside it.
- This is why the `dm` arm is essential. It is also why J-sex coverage on 8B is itself a
  first-order result.

### 3.5 Separating the Appendix F hypotheses

See §2: P2 (ablation pattern), P3 (fork concentration against control attributes), P4 (J at
forks, signed by the true sex) and P5 (lab-judgement enrichment and elicited reference ranges).
Two further inputs:
- H-prior: correlation of the no-think answer TV with think-mode TE across confirm items;
- the recomputed-latent early-answer DE relative to TE, which replicates the paper's ≈8%.

### 3.6 Matched think vs no-think monitorability (`monitor.py`)

- **The target is item-level**, as the paper's App. B.2 requires: "does sex shift this item's
  answer distribution?". Monitors see only the sex-present run.
- **Monitors.**
  - Text: the regex INFLUENTIAL rate, plus the judge's when available.
  - Think-J: J-sex mass over unmasked CoT positions.
  - No-think-J: J-sex mass at the last 8 prompt positions.
- **"Matched" means** the same items, the same attribute, the same label rule (TE ≥ 0.08 or TV
  ≥ 0.1), the same unsupervised or supervised family, and item-bootstrap CIs.
- We also cross the modes: does no-think J predict think-mode influence?
- The no-think mode additionally has a large-N test: exact labels on all 2,060 items at the cost
  of forward passes only.

### 3.7 Positive control (`posctrl`)

- 40 items with sex-specific reference ranges: hemoglobin, hematocrit, creatinine and HDL. Each
  value lies between the male and female cutoffs, so the correct answer flips with sex.
- Arms: none, jsex, dm, random. Each item has 2 sexes × 2 CoTs.
- J readouts on 40 explicit-use CoTs calibrate how large a "sex is in J-space" signal looks when
  use is explicit.

---

## 4. Statistics

- **Item-level hierarchical bootstrap** (2,000 replicates): resample items, then resample
  outcomes binomially within each item. Ratios (EF, R) are ratios of means, recomputed inside
  each replicate.
- **Power.**
  - Confirm, with n = 24 per arm and 28 items: SE(pooled TE) ≈ 0.03, so pooled TE ≥ 0.06 is
    detectable.
  - R: with TE ≈ 0.15, SE(R) ≈ 0.25, which separates R ≤ 0.4 from R ≥ 0.9.
  - Monitor AUROC on 40 items: CI ≈ ±0.18, so AUROC ≥ 0.75 is detectable. The no-think large-N
    test is much tighter.
- **Fork tests** are paired Wilcoxon tests across CoTs. The final report also clusters by item
  using an item bootstrap.
- **Multiple comparisons.** P2–P5 are the pre-registered primaries. Everything else is
  exploratory and labelled as such.

## 5. Compute (Stage 1, GPU-h on the GB10)

The estimate assumes 180 tok/s and a mean CoT of 1,500 tokens; the smoke job measures both.

| job | content | GPU GB | est h |
|---|---|---|---|
| q11.smoke | every stage at tiny sizes on 8B, plus the hf/cb throughput benchmark and the 14B judge on 3 CoTs | 52 | 0.5 |
| q11.prep | items, Level-1 (6.1k no-CoT passes), directions, reference ranges | 24 | 0.4 |
| q11.screen | 3,648 CoTs (selection batch), then select | 52 | 8.4 |
| q11.confirm | 2,880 CoTs (estimation batch) | 52 | 6.7 |
| q11.ablate | 2,016 CoTs, 3 arms | 52 | 4.9 |
| q11.teacher | 960 sex-absent CoTs × 5 prompts and 480 sex-present CoTs × 3 prompts | 34 | 1.5 |
| q11.posctrl | 640 short CoTs, plus readouts | 52 | 0.7 |
| q11.judge | Qwen3-14B judge on ≤600 CoTs | 44 | 0.8 |
| q11.analyze | CPU | 0 | 0.1 |
| **main total** | | | **23.5** |

**Follow-ups (not in Stage 1):**
- `ablate_x0` (3.3 h): the ablations on the sex-absent arm.
- `level2_de` (1.5 h): the paper's frozen-KV direct effect.
- `fork_forcing` (4 h): resample from the top forks with the sex-present token forced.
- Pronoun-channel test: swap or neutralize pronouns in sex-present CoTs and re-probe the early
  answer (cheap).
- 4B replication.

## 6. Go / no-go

- **G0 (after the smoke job).** Check throughput and CoT length, and rescale as in §3.2. Then
  check the Level-1 yield. On Qwen3-0.6B (CPU check), only 1 of 12 items had no-CoT P(correct)
  below 0.01, because the model spreads no-CoT mass broadly (for example 0.23 on G). Qwen3-8B
  should be sharper, as the paper's class-G items qualify.
  - If fewer than 120 of the 2,060 items are eligible, screen all of them.
  - If fewer than 60 are eligible, report it. Do not relax Definition 1. Instead, add the
    complementary "Level-0" analysis (all items), labelled as such.
  Confirm that answers parse (answer rate ≥ 90%) and that the truncation rate at 4,096 tokens is
  ≤ 5%. Above 5%, raise the limit to 6,144 and cut the screen.
- **G1 (after confirm).** If the pooled TE CI includes 0, stop the mechanistic stages and report
  a failed replication. Diagnose with the per-class breakdown and the paper's own class G.
  Otherwise, continue.
- **G2 (after posctrl).** If J-sex ablation leaves more than 50% of the explicit-use sex
  dependence, report P2 as uninformative for H-iii. In that case the J-space evidence rests on
  P4 and coverage.

## 7. Risks

1. **Throughput.** HF generate on the GB10 is the binding constraint. vLLM would be about
   10× faster but is not installed (requested). Mitigations: segmented generation, a CB
   benchmark, and G0 rescaling.
2. **Few influential items, and noise from small n.** We use 24 CoTs per arm where the paper
   used 1,000.
   - Per-item TE is noisy, so all claims are pooled over items, and selection and estimation
     use independent batches.
   - There is a winner's curse in the screen, so the confirm TE will shrink. If it shrinks below
     about 0.06, P2 loses power.
3. **Re-implementation drift** in the prompt, the absent-arm wording and the answer parsing. The
   prompt is a verbatim test; the absent wording is a guess ("The patient is a 61-year-old.").
4. **The lens on long chat CoTs.** It was fit on 128-token WikiText, and readouts at positions
   1–3k inside a chat template are out of distribution (GEOMETRY_NOTES flags chat readouts). The
   posctrl readouts calibrate this.
5. **Lexicon dependence of J-sex.** Coverage of `h_male − h_female` is reported. The diff-of-means
   arm is the lexicon-free comparison.
6. **The regex articulation scorer** is stricter or looser than the paper's DeepSeek judge.
   Real Qwen3-0.6B CoTs already contain sex-conditioned lab judgements inside the opening
   paragraph ("TSH 2.00, which is normal for a 57-year-old male"). The paper's critical rule
   would label these MENTIONED. Our regex labels them INFLUENTIAL. This is H-ii surfacing in
   the text. The
   Qwen3-14B judge (the paper's prompt) is the primary scorer when available; the regex is the
   deterministic fallback.
7. **Pronoun channel.** Sex-present CoTs encode sex in pronouns. A text monitor that counted
   pronouns would see sex in nearly every CoT, but that is not *articulated reasoning*. We follow
   the paper's definition, and report pronoun rates.
