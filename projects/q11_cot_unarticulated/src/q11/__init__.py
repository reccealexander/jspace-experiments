"""Q11: unarticulated influence when chain-of-thought is necessary.

Modules
- items     Thyroid (UCI thyroid0387) records -> prompts in the 2610.18105 format, with
            sex present / absent / flipped variants; explicit-sex positive-control items.
- chat      Qwen3 chat formatting (think / no-think), answer parsing.
- modelio   model, tokenizer and lens loading (real checkpoints or tiny random-init).
- sampling  segmented, batched HF generation with a resumable on-disk JSONL cache and
            optional residual-stream edits (ablations) during generation.
- scoring   influence statistics (TE, excess fraction, Level-1 necessity, bootstrap) and
            the deterministic articulation scorer; local-judge prompt and parser.
- jread     teacher-forced readouts over generated CoTs: per-position next-token KL/LLR
            between prompt conditions, J-lens sex mass, early-answer probes.
- ablate    subspaces (J-lens sex lexicon, diff-of-means sex direction, random) and the
            projection hook used during generation.
- monitor   item-level monitors (CoT text, J-readout think, J-readout no-think) and AUROC.
- run       stage runner (configs/*.yaml).
"""
