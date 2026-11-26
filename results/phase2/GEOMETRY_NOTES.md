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
