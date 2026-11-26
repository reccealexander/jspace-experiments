# Phase 1a: interaction lens (2026-11-22, written up 2026-11-26)

Script: `scripts/interaction_lens.py`. Data: `1a_qwen3-{4b,8b}.json` and `.log`.

## Setup

**Interaction.** `I(A,B) = d2z/da db` of the final-position logits, for
`h <- h + a s u_A + b s u_B` at one residual site. It is computed as a central
difference of exact first derivatives and checked against the finite interaction
at intervention scale: median cosine 0.97 (4B) and 0.90 (8B) at 10% of the
residual norm.

**Test 1, composition.** 64 (argument, relation) pairs from flexible-generalization
(France x capital -> Paris, and so on), 3 neutral carrier prompts, depths
0.4-0.7. J-lens vs logit-lens vs random directions, plus attention frozen at the
clean patterns.

**Test 2, interaction graph.** The 10 most active J-lens concepts at the final
token of 20 two-hop prompts, at 2 depths, against 10 inactive J-lens concepts and
10 random directions.

## Results: negative for composition

1. **J-lens interaction does not compose.** The answer's median rank in `I` is
   9k-19k of 152k on both models. That matches random direction pairs (8k-15k).
   4-way identification of the right relation's answer is 22-26%, against 25%
   chance. The finite interaction at 10% and 30% of the norm behaves the same.
2. **Readouts are generic.** The same tokens dominate regardless of the pair
   (" Allen", " Alter", whitespace, `<|endoftext|>`). At a single site, the
   second-order term is mostly a pair-independent curvature direction.
3. **The interaction is mostly non-attention.** Freezing attention patterns
   keeps 55-71% of `‖I‖`, with cos(I, I_frozen) of 0.86 (4B) and 0.67 (8B).
4. **Logit-lens pairs at late depth are the exception.** On 8B at 69% depth, the
   answer's median rank in `I` is 384, 17% land in the top 10, and
   identification is 40%. Those directions sit near the output, so this is most
   likely association between output tokens rather than composition of concepts.
5. **The graph difference is not specific to active concepts.** On 4B, active
   pairs interact more strongly than inactive J-lens pairs (2.47 vs 1.90 at
   L18). On 8B they are equal (3.52 vs 3.53). On both models, J-lens directions
   interact more than random ones (1.1-1.5), which is consistent with 1c's
   finding that J-space directions are about 2x more nonlinear.

## Interpretation

Composition of two concepts is not found in the single-site second-order
response. At intervention scales, single-site combination is roughly additive
plus a generic curvature term. If composition is real, it most likely happens
*across positions and layers* (attention moving the argument's representation to
where the relation is read), not in the local Hessian at one site.

Possible follow-ups (not run):

- (a) Subtract the pair-independent component (the mean `I` over random pairs)
  and rescore.
- (b) Cross-position composition: inject the argument at its own token and the
  relation at the relation word, and read the interaction several layers later.
