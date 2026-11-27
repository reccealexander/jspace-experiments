# Phase 2A: J-lens geometry across Qwen3 models (2026-11-22, notes 2026-11-26)

Script: `scripts/compare_models.py` (part A). Data: `geometry.json`. Log: `compare.log`.

## Method

The teacher is Qwen3-32B, with Neuronpedia's lens. 2,000 shared single tokens:
the eval-set words plus a random sample of word-like ASCII tokens. For each
model and each layer, take unit J-lens vectors `normalize(W_eff[S] J_l)`. Models
are compared by linear CKA between centered token Gram matrices. This is
width-independent and needs no learned alignment.

The readout comparison (part B) did not run: loading the 32B teacher caused a
system-wide out-of-memory kill (2026-11-22 20:02).

## CKA with the teacher, mean by depth band (student layers matched to the teacher layer at the same relative depth)

| model | logit-lens | early (<38%) | band (38-92%) | late (>92%) |
|---|---|---|---|---|
| 14B | 0.934 | 0.867 | 0.873 | 0.919 |
| 8B | 0.867 | 0.691 | 0.761 | 0.885 |
| 4B (distilled) | 0.839 | 0.692 | 0.735 | 0.851 |
| 4B-Base | 0.830 | 0.679 | 0.736 | 0.833 |
| 1.7B (distilled) | 0.772 | 0.600 | 0.681 | 0.820 |
| 1.7B-Base | 0.743 | 0.629 | 0.677 | 0.767 |
| 0.6B (distilled) | 0.710 | 0.515 | 0.569 | 0.760 |

Base vs its own distilled release (CKA): 4B: logit 0.992, early 0.770, band
0.831, late 0.912. 1.7B: logit 0.990, early 0.775, band 0.869, late 0.930.

## Findings (preliminary: one token set, no confidence intervals yet)

1. **Alignment with the teacher grows with student size.** In the workspace band
   it rises from 0.57 (0.6B) to 0.87 (14B).
2. **Distillation leaves the workspace band's alignment with the teacher
   unchanged and raises late-layer alignment.** Base → distilled in the band:
   4B 0.736 → 0.735, 1.7B 0.677 → 0.681. In late layers: 4B 0.833 → 0.851,
   1.7B 0.767 → 0.820. Logit-lens alignment also rises slightly (0.830 → 0.839,
   0.743 → 0.772). Early-layer alignment drops for 1.7B (0.629 → 0.600). This
   fits H1: output-matching distillation aligns output-proximal geometry, not the
   workspace.
3. **Distillation still changes the J-space substantially.** Base-vs-distilled
   CKA is 0.77-0.93, while their unembeddings stay nearly identical (0.99). So
   distillation moves the workspace, but not toward the teacher's geometry.
4. **Depth correspondence.** Student band layers (mean depth 0.65) best match
   teacher layers at about 0.8 depth, at every size. This could mean students
   reach teacher-like representations relatively deeper, or it could be a bias
   of max-CKA toward the teacher's late layers. It needs a control.

## Caveats

- No confidence intervals. Bootstrap over tokens is next.
- Base → released mixes the off-policy and on-policy distillation phases, plus
  chat formatting.
- Which teacher (32B or 235B) was used for each student is not stated.
- One token set.

---

## Update 2026-11-27: confidence intervals and readouts

`geometry_bootstrap.json`: 95% intervals from 500 half-samples of the 2,000 tokens,
paired across models, plus a disjoint set of 2,000 random word tokens.
`readouts.json`: J-lens top-10 overlap with the teacher's readout at matched depth,
on 60 raw-text prompts (40 multihop eval prompts plus 20 WikiText snippets), with
95% intervals from resampling prompts. Qwen3-32B is run layer by layer
(`scripts/streamed.py`).

### Base → distilled change in CKA with the teacher (point [95% CI] | disjoint token set)

| | early | band (38-92%) | late (>92%) | logit lens |
|---|---|---|---|---|
| 4B | +0.012 [0.003, 0.022] \| −0.033 | −0.000 [−0.007, 0.007] \| −0.023 | **+0.018 [0.015, 0.020] \| +0.027** | **+0.009 [0.008, 0.009] \| +0.007** |
| 1.7B | −0.029 [−0.039, −0.019] \| −0.065 | +0.004 [−0.003, 0.011] \| −0.012 | **+0.053 [0.050, 0.056] \| +0.066** | **+0.029 [0.028, 0.030] \| +0.031** |

**Geometry result (robust on both token sets):** distillation moves the *late*
J-lens geometry and the unembedding toward the teacher. The workspace band
does not move toward the teacher; if anything it moves slightly away on the
disjoint token set. The early layers are inconsistent between the two token
sets. Absolute CKA values depend strongly on the token set (0.05-0.12 lower on
the random set), so only the signs of the differences should be read.

### Readout agreement with the teacher (top-10 overlap, 95% CI over prompts)

| | band | late | output |
|---|---|---|---|
| 14B | 0.203 [0.195, 0.212] | 0.451 | 0.613 |
| 8B | 0.136 [0.129, 0.145] | 0.411 | 0.580 |
| 4B | 0.123 [0.117, 0.130] | 0.364 | 0.554 |
| 4B-Base | 0.112 [0.107, 0.118] | 0.356 | 0.575 |
| 1.7B | 0.113 [0.105, 0.123] | 0.295 | 0.514 |
| 1.7B-Base | 0.102 [0.095, 0.111] | 0.309 | 0.542 |
| 0.6B | 0.078 [0.072, 0.084] | 0.213 | 0.448 |
| **Δ 4B (distilled − Base)** | **+0.011 [0.008, 0.014]** | +0.008 [−0.001, 0.017] | **−0.021 [−0.028, −0.014]** |
| **Δ 1.7B (distilled − Base)** | **+0.011 [0.008, 0.014]** | −0.015 [−0.021, −0.008] | **−0.028 [−0.036, −0.020]** |

- Readout agreement grows with size at every depth.
- **On raw text, distillation slightly raises agreement in the workspace band
  (+0.011 for both pairs) but lowers output agreement** (−0.02 to −0.03). The
  Base models' next-token predictions on raw text match the 32B teacher better
  than the distilled students' do.
- Likely reason: distillation was done on chat and reasoning data, so raw text is
  off-distribution for it, and Base models are strong raw-text predictors.
- **Next:** repeat the readouts on chat-formatted prompts (thinking disabled),
  which are the distribution distillation actually optimized.

So geometry and readouts disagree on where distillation acts: geometry points to
late layers, raw-text readouts to the band. They measure different things.
Geometry is a property of the lens vectors across tokens; readouts describe what
is active on particular inputs. Chat-distribution readouts are needed before
drawing a conclusion.
