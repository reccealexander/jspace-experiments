"""Q10: is self-report gated by J-space membership?

Modules
-------
data       concept / question / baseline-word lists and the deterministic concept filter
modelio    model + lens loading, layer access (plain HF and peft-wrapped)
lensops    J-lens readout geometry: W_eff, readout spectrum, J / non-J decompositions,
           norm-matched random controls, slot J-energy metrics
inject     forward hooks: clamped / additive injection, J-ablation, residual recording
prompts    report-first / answer-first / three-way-source prompts and teacher-forced layouts
scoring    deterministic scorers (JSON parse, exact match, teacher-forced slot metrics)
harness    the per-(concept, question) experiment loop, resumable JSONL output
stats      Wilson, AUROC, cluster bootstrap, sign-flip permutation
analyze    summary tables and pre-registered contrasts from trials.jsonl
lora       report-LoRA trainer (injection active during training)
refit      Jacobian-lens refit of a LoRA-merged model + lens comparison
spectrum   readout-spectrum / J-rank report for one model
"""
