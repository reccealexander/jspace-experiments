# Open questions: the 25 projects

These questions came from a literature survey run on 2026-11-27 by six research agents, then merged and ranked. The ranking, sources and caveats are in `~/mechinterp/open-questions-2026-11-27.md` on the Mac.

**Scores**
- **I**: impact if solved, 1–5.
- **P**: plausibility for one project on one 128 GB GPU, with open models up to about 32B, 1–5.
- **Fit**: how much of this repo's J-lens/Qwen3 tooling can be reused.
  - ★★★ direct reuse
  - ★★ partial reuse
  - ★ new infrastructure needed

**Status**: projects Q01–Q12 are active, and each has a directory under `projects/`. Q13–Q25 are described here but have not started.

**Warning**: several of the 2026 references were read only at the abstract level, or come from LessWrong posts. Each project must verify the papers it relies on and check that it has not been scooped before committing to a design.

---

## Tier 1

### Q01. Is concept composition computed across positions rather than at a single site?
`projects/q01_cross_position_composition` · I 5 · P 4 · ★★★

**Question.** Are composition and binding of J-space concepts computed across positions? Concretely, do attention-mediated (QK/OV) second-order interactions between J-directions at *different* token positions carry the composition that single-site interactions do not?

**Motivation.** Our Phase 1a found that same-site Hessian interactions between J-lens concepts are no better than random directions.

Other results point the same way:
- The workspace paper lists "beyond a bag of concepts" and "how content enters" as open (2607.15495 §9).
- Role binding cannot be decoded from J-space (Bag of Concepts, 2611.19176).
- Attention *transports* variables into J-space, but nobody has identified the gate (Gathered, Not Admitted, 2608.15022).
- Lorsa found no QK composition (2504.20938).
- The H-space repo (github.com/RaphaelKhalid/hspace) reports that second-order structure is "context-switched", and it left the cross-position J×J block untested.

**Hypotheses.**
- H1: on two-hop prompts, the mixed partial ∂²z_answer / ∂h_{t1}·u_A ∂h_{t2}·u_B, with the two concepts at different positions, ranks the composed answer far above both random pairs and same-site pairs.
- H2: freezing attention patterns removes most of that interaction, while freezing MLPs does not.

**First experiment.** On Qwen3-8B (and 1.7B), compute exact and finite-difference cross-position interactions. Use two-hop prompts and two-entity binding prompts. Controls: Σ-matched random directions, same-site pairs, logit-lens pairs. Then add QK/OV attributions for the broadcast heads.

---

### Q02. What does J-space miss?
`projects/q02_unverbalizable_map` · I 5 · P 4 · ★★★

**Question.** Which information is linearly decodable and causally used, but absent from J-lens readouts? How much of what a trained natural-language autoencoder (NLA) verbalizes comes from an activation's J-space projection, and how much from its complement?

**Motivation.**
- J-space carries less than 10% excess variance, yet NLAs reach FVE (fraction of variance explained) of about 0.7.
- An NLA found "user is Russian" where the J-lens did not (2607.15495).
- The NLA paper lists "what NLAs cannot verbalize" as untested (transformer-circuits.pub/2026/nla).
- In Viswanath's LessWrong experiments on Llama-70B, the model reports injected J-components 80% of the time and non-J components 0%, while an NLA reads both.
- An organism with unverbalized evaluation awareness defeats all current methods (2611.09945).

**Hypotheses.**
- H1: content planted along directions orthogonal to J-space is detected by probes, and sometimes by NLAs, but never by the J-lens or self-report.
- H2: NLA claims that come from the J-complement are less often faithful.

**First experiment.**
1. Obtain or train an NLA for a Qwen3 model.
2. Feed it norm-matched J-projections and J-complement projections, and measure FVE and claim overlap.
3. Plant facts, triggers or markers along J-aligned versus J-orthogonal directions, in linear and XOR forms.
4. Measure detection by probe, J-lens, NLA, and self-report.

---

### Q03. Does optimization pressure evict content from J-space, or only from text?
`projects/q03_obfuscation_pressure` · I 5 · P 3–4 · ★★

**Question.** Optimization pressure against a CoT monitor, or against a J-lens monitor, can hide content. Does it remove that content from J-space, or only from the text? Does refitting the lens recover it?

**Motivation.**
- Obfuscated activations arise from representation drift during RL (Obfuscation Atlas, 2602.15515).
- Models evade probes they have never seen (Neural Chameleons, 2512.11949).
- GCG evades a J-monitor in models up to 1.5B (2610.04316).
- Training on documents about monitoring raises undetected deception from 1.7% to 25.7% (2605.15257).
- Nobody has tracked J-space contents through obfuscation training.

**Hypotheses.**
- H1: a CoT-monitor penalty removes the concept from text but not from J-space.
- H2: a J-readout penalty drives the concept off J-space. A refitted lens or a probe still recovers it, and flexible-use tasks that depend on the concept degrade. This last point is the prediction from selectivity theory.

**First experiment.** Qwen3-8B (or 4B), LoRA GRPO on a hint-use or reward-hack environment. Arms: CoT-monitor penalty, J-readout penalty, probe penalty. At each checkpoint, measure the frozen-lens and refit-lens J-activation, the effect of J-ablation on the behavior, and flexible-use probes.

---

### Q04. Automatization: does practice remove a computation's dependence on J-space?
`projects/q04_automatization` · I 4–5 · P 4 · ★★★

**Question.** As a task is practiced more, does the computation's causal dependence on J-space fall, and does it follow a dose-response curve?

**Motivation.**
- The workspace paper's flexible-versus-automatic account is post hoc. The paper also warns that practiced misaligned behaviors may bypass J-space (2607.15495 §3.5, §9.2).
- How interpretable an organism is depends on how it was made (Model Organism Lottery, 2607.01033).
- Nobody has measured a dose-response.

**Hypotheses.**
- H1: with more fine-tuning steps on a fixed two-hop family, J-swap success and J-ablation damage fall while task accuracy holds.
- H2: the intermediate stays decodable outside J-space.
- H3: tasks that consume the intermediate in several different ways resist automatization.

**First experiment.** LoRA-train Qwen3-8B (or 4B) on a synthetic two-hop family, with a "flexible" arm (many downstream uses of the intermediate) and a "rigid" arm (a single use). Run J-swap, top-k J-ablation, and outside-J probes at log-spaced checkpoints, at matched accuracy.

---

### Q05. Do interpretable directions sit in the sharp subspace of the downstream Jacobian/Hessian?
`projects/q05_sharp_directions` · I 4 · P 5 · ★★★

**Question.** Do J-lens directions, along with SAE and CAA directions, concentrate in the sharp subspace of the downstream Jacobian/Hessian? Does that explain why they are more nonlinear than random directions, and where linearity breaks down?

**Motivation.**
- For CAA steering vectors, the top Hessian eigenvectors hold 1–5% of the vector's norm yet reverse the behavior. Their Gauss–Newton analysis attributes the sharpness to the downstream Jacobian (Sharp Directions, 2610.16084).
- Our Phase 1c found J-directions about 2× more nonlinear than random ones, with Taylor breakdown between 0.3× and 1× ‖h‖.
- The J-lens selects high-gain modes that resemble Lyapunov modes (2610.31955).

**Hypotheses.**
- H1: the sharp-energy fraction ranks J > SAE ≈ CAA > random.
- H2: the sharp fraction predicts each direction's linearity radius.
- H3: J-directions with the sharp component projected out keep their swap and report effects, but become more linear.

**First experiment.** Lanczos or Hessian-vector-product eigen-decomposition of the steering Hessian at 3 layers, for 3 Qwen3 sizes. Compare the sharp fraction for J-lens, Qwen-Scope SAE, CAA and random directions. Regress it on the Phase 1c linearity radii.

---

## Tier 2

### Q06. Are NLA confabulations the target model's own runner-up candidates, or the verbalizer's priors?
`projects/q06_nla_confabulation` · I 4 · P 5 · ★★★

**Motivation.**
- The NLA paper suggests a "490 vs 491" thematic-guess hypothesis but does not test it.
- Verbalizers inject their own parametric knowledge (2509.13316).
- WorkspaceBench (LessWrong, Sep 2026) finds that nearly every NLA readout contains a contradicted claim.

**Hypotheses.**
- H1, target uncertainty: false specifics rank high in the target's J-lens readout and output distribution at that position.
- H2, verbalizer prior: false specifics track what the verbalizer would say from the text alone.

**First experiment.**
1. Collect NLA or activation-oracle (AO) claims that can be checked against the context.
2. Rank each false entity in the J-lens and logit-lens readouts, compared with the true entity and random entities.
3. Compare with a text-only verbalizer baseline.
4. Repeat with facts that are fine-tuned only into the target model.

---

### Q07. Do transcoders, CLTs and the J-lens beat frozen or random baselines?
`projects/q07_random_baselines` · I 4 · P 5 · ★★

**Motivation.**
- SAEs with frozen random weights nearly match trained ones (0.88 vs 0.90 AutoInterp). That paper lists transcoders and crosscoders as future work (2602.14111).
- Non-neuron transcoder features stay near their initialization (Neurons in Disguise, 2610.24521).
- Neuron-basis circuits match SAE circuits (RelP, 2601.22594).

**First experiment.**
- Train per-layer transcoders (PLTs) and a small cross-layer transcoder (CLT) on Qwen3-0.6B/1.7B in four variants: trained decoder, frozen random decoder, frozen random encoder, neuron-initialized.
- Compare replacement KL, attribution-graph completeness and patching faithfulness against a sparsified-MLP neuron baseline.
- Add a J-lens fitted on a re-initialized Qwen3, and on a Qwen3 with shuffled weights.

---

### Q08. Where in depth does on-policy distillation act, and do forward-KL and reverse-KL distillation leave distinct fingerprints?
`projects/q08_distillation_depth` · I 4 · P 4–5 · ★★★ (extends Phase 2)

**Motivation.**
- The finding that OPD only reweights shared features was tested at one mid-depth layer (2609.35210).
- Reverse-KL OPD transfers skills, and forward KL transfers facts (2610.09639), but nobody has given a mechanism.
- RL drift rises with depth (2609.15064).
- J-spaces agree up to a rotation (2611.33304).
- Our Phase 2 confounds are the unknown teacher, the mixed off-policy and on-policy phases, and the unknown KL direction.

**First experiment.**
1. Controlled distillation of Qwen3-0.6B/1.7B-Base from a 4B/8B teacher.
2. Arms: forward-KL, reverse-KL, SFT on teacher rollouts, and GRPO, matched on KL to the base model.
3. At every layer: J-lens geometry, Procrustes alignment to the teacher, and swap readouts.
4. Graft the last k layers onto the base model to test where the change lives.
5. Fingerprint Qwen3-Base→Qwen3 against these reference arms to infer its unknown recipe.

---

### Q09. Through which internal channel do hidden traits pass under on-policy distillation, and do defenses hold?
`projects/q09_subliminal_opd` · I 4 · P 4 · ★★★

**Motivation.**
- Subliminal and misalignment transfer happens under OPD, even across different initializations (2610.30884, 2605.12798), but these results are only behavioral.
- The channel that carries the trait determines whether it can be audited. Single-token traits ride the vocabulary geometry (2606.22019), which fits our Phase 2 finding that late layers and the unembedding moved.
- The defenses Stifle (2610.13536) and Corridor (2609.01091) were tested only under SFT.

**First experiment.** Give a teacher a trait, starting from the same initialization as the student, via a system prompt or LoRA. Distill it with OPD on number or math data. Localize the trait by layer grafting, unembedding-row edits, and J-space readouts. Then test both defenses under OPD.

---

### Q10. Is self-report gated by membership in J-space?
`projects/q10_reportability_gating` · I 4 · P 5 · ★★★

**Question.** Is self-report gated by J-space membership? And does training a model to report a state move that state into J-space?

**Motivation.**
- In Garcia's LessWrong experiments on Qwen3.6-27B, there are 322 exact reports when the model answers first and 0 when it reports first. This suggests the model conditions on its own output.
- A "pain" state is decodable and causally active, but is never reported unless a LoRA is trained to report it (2611.10123).
- Detection and identification use separate circuits (2603.21396).
- Open models report interventions at chance, yet probes recover them (2608.20569).

**First experiment.**
- Across Qwen3 0.6B–32B, inject norm-matched J-components and non-J components within the linear regime.
- Run report-first and answer-first protocols, and separate detection from identification.
- Train a report LoRA, then measure whether the J-energy of the reported state rises.

---

### Q11. Unarticulated influence when chain-of-thought is necessary
`projects/q11_cot_unarticulated` · I 4 · P 5 · ★★★

**Question.** When CoT is necessary for the task, is unarticulated influence caused by explicit reasoning that is never written down, or by implicit bias? Is no-think-mode J-space more monitorable than think-mode CoT text?

**Motivation.**
- In models up to 31B, patient sex sways at least 19% of answers that require CoT, and the CoT almost never mentions it. The paper leaves the mechanism open in its Appendix F (2610.18105).
- Seven patching analyses fail to localize the authority-hint effect (2611.01620).
- A THINK subspace leaks into no-think mode in Qwen3 (2609.28682).

**First experiment.**
1. Use the public code from 2610.18105 with Qwen3-8B.
2. Track the J-activation of sex-related concepts during the CoT.
3. Ablate those directions and measure how much of the influence remains.
4. Compare matched think-mode and no-think-mode monitorability.

---

### Q12. Can sandbagging be detected because the correct answer is still held internally?
`projects/q12_sandbagging` · I 4 · P 4–5 · ★★★

**Question.** Can we detect sandbagging by checking whether the correct answer is held internally? Does the detector still work with matched benign adapters and against an adaptive attacker?

**Motivation.**
- Probes detect fine-tuning rather than sandbagging: they flag 99% of benign adapters.
- An adaptive attacker drops the text-audit AUC from 0.978 to 0.56 (2611.14950).
- The workspace paper's answer-thrashing case shows that a model can represent the correct answer while it outputs a wrong one.

**First experiment.**
- Build a password-locked Qwen3-8B (or 4B) and matched benign adapters.
- Detector: the J-rank of the correct answer token before the model writes a wrong one.
- Baselines: probes and black-box methods.
- Finish with one adaptive retraining round against the detector.

---

### Q13. Is the error mass in replacement models compositional?
I 4–5 · P 4 · ★★

**Question.** Is the replacement-model error mass ("dark matter") mostly compositional, i.e. products of features with context-dependent transforms?

**Motivation.**
- The MOLT authors proposed this but did not test it.
- Error nodes dominate J-lens attribution graphs.
- Non-neuron structure remains unattributed (2610.24521).
- The faithfulness gap grows with depth (2609.15533).

**First experiment.** Train a per-layer transcoder on Qwen3-0.6B. Regress the per-site error on outer products of upstream features and context features, and compare with a linear baseline.

---

### Q14. Controls for claims about model comparison
I 3–4 · P 5 · ★★★

**Question.** How large are seed-noise bands for differences between models? Is cross-size similarity still there after null calibration?

**Motivation.**
- Two SFT reruns of the same model are more than half as far apart as either is from the base model (2610.17093).
- Random-initialization models get *higher* CKA than trained ones (2605.23315).
- Network width inflates similarity scores (2602.14486).
- The Qwen3 size ladder is itself distilled from larger models.

**First experiment.**
- Run 4–8 seed reruns each of small OPD, SFT and GRPO on Qwen3-0.6B.
- Recompute the J-geometry differences with permutation nulls and random-initialization controls.
- Add a model family trained without distillation (OLMo or Pythia).

---

## Tier 3

### Q15. When does J-space emerge during training?
I 3–4 · P 5 · ★★★

**Question.** When does J-space emerge across pretraining, SFT, DPO and RLVR? Does it appear gradually or abruptly, and does it track latent multi-hop ability?

**First experiment.** Fit lenses on about 15 OLMo-3-7B checkpoints. Track the workspace-onset metrics, broadcast-head gain, and swap success on two-hop items. Unofficial per-checkpoint lenses for OLMo-3-32B already exist, so the scoop risk is moderate. References: 2607.15495 §9; 2610.21025.

### Q16. Does J-space depend on the corpus the lens is fitted on?
I 3 · P 5 · ★★★

**Question.** Is J-space a property of the model, or of the (model, fitting-corpus) pair?

**First experiment.** Fit lenses on pretraining, chat, thinking and agent corpora. Compare the lenses with union-of-cones and containment distances, and test swap and introspection on chat-format tasks. Background: lenses fitted on different languages disagree on the top token up to 87% of the time (Sparse Readout Prism, 2609.01936). Our raw-text and chat readouts also disagree.

### Q17. Where are J-space's boundaries, independent of any lens?
I 3 · P 5 · ★★★

**Question.** Is there a lens-independent way to locate the workspace's boundaries? Is the "empty early third" an artifact of the J-lens?

**First experiment.** Compare layer-onset under J, R, J++, ω-J and the logit lens against a lens-free criterion, such as Patchscope transplant reports or ignition bimodality. The R-lens (LessWrong, Aug 2026) finds concepts at layers 2–5. Theory work derives a curvature bias in the J-lens (2608.25347).

### Q18. The activation premium
I 4 · P 4 · ★★

**Question.** For which kinds of property do activation verbalizers beat both linear probes and a same-size model that sees the full context but no activations? Can claims be scored without labels?

**First experiment.** A four-arm comparison on Qwen3-8B (probe, full-context fine-tune, AO, NLA followed by a grader), plus claim scoring by deletion, persistence and sampling. References: 2606.02609, 2605.26045, Transluce AO scaling (Aug 2026), RECAP 2607.20379.

### Q19. Does the J-lens close the gap between AuditBench tools and agents?
I 4 · P 4 · ★★

**Question.** Does the J-lens close the tool-to-agent gap on AuditBench without needing a reference model to diff against?

**First experiment.** Add a J-lens tool to the investigator agent on the released Qwen3-14B organisms (2602.22755). Compare against scaffolded black-box tools and the perplexity-differencing baseline (2605.00994). This needs a budget for frontier-model API calls.

### Q20. Can we find suppressed features without supervision?
I 4 · P 4 · ★

**Question.** Can the inactive or suppressed features that matter ("why not X?") be found without supervision?

**First experiment.** Rank inactive features by their attributed distance to their activation threshold. Validate on the known/unknown-entity (hallucination) circuit. References: the limitations section of the circuit-tracing methods paper; Kamath et al., QK attribution.

### Q21. Attention superposition in a real model
I 4 · P 4 · ★

**Question.** Can we confirm a case of attention superposition in a real LLM, and split a polysemantic attention head into monosemantic heads?

**First experiment.** Find Lorsa units that project onto three or more heads in Qwen3-1.7B. Compare collective and single-head ablation with attention patterns frozen. Distill one head into k heads. References: HeadVis (May 2026); Lorsa.

### Q22. What is the mechanism of emergent misalignment?
I 4 · P 4 · ★

**Question.** Is emergent misalignment (EM) driven by a shared persona subspace, or by data-specific directions?

**First experiment.** A pre-registered head-to-head comparison on shared model organisms, testing transfer and the effect of projecting out each candidate subspace. The competing accounts are 2607.21356, 2608.29118 and 2605.00842.

### Q23. Early-warning drift monitors during RL
I 4 · P 4 · ★★

**Question.** Can drift monitors that are never trained against give early warning of reward hacking during RL?

**First experiment.** Use the open Qwen3-4B reward-hacking environments (2611.09828). Log persona, task-badness and J-space drift at each checkpoint, and measure lead time and false alarms on benign RL. Related: 2611.14996, 2606.07631.

### Q24. Do intermediate J-swaps work only through answer leakage?
I 3 · P 5 · ★★★

**Question.** Do intermediate (bridge) J-swaps succeed only because the answer leaks?

**First experiment.** Run windowed swaps on shortcut-free SOCRATES items with the answer direction projected out, and the reverse, across Qwen3 0.6B–32B. Background: in Nanda's replication, swapping the answer dominated. Layer-order inversion (2601.03542) is also relevant.

## Tier 4: highest ceiling, but real method risk

### Q25a. Manifold-unit featurizers
I 5 · P 3

**Question.** Can a featurizer whose basic unit is a manifold beat SAEs on ground truth and recover causal manifolds in an LLM?

References: Goodfire 2604.28119; SMIXAE 2605.09224; BOWS 2603.09972.

### Q25b. From per-prompt graphs to algorithms
I 5 · P 3

**Question.** Can per-prompt attribution graphs be merged into algorithm-level descriptions that recover the addition helix and the counting manifold, instead of shattering them?

References: Circuits landscape (Aug 2025); CIRCUS 2603.00523; CTA 2608.27510.

### Q25c. Parameter decomposition of cross-position circuits
I 4 · P 2–3

**Question.** Can parameter decomposition capture cross-position circuits (QK composition, induction heads), scaled to about 0.5B parameters?

References: VPD 2610.20748; ASPD 2609.37731.
