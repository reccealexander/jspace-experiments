# Phase 0.2 smoke test (2026-11-19)

Prompt: "Fact: The currency used in the country shaped like a boot is". Lenses from
neuronpedia/jacobian-lens (Salesforce-wikitext fits). Raw output in smoke_qwen3-*.txt.

- Adapter: jlens unembed(final residual) == HF logits exactly (max abs diff 0) for 1.7B/4B/8B.
- Behaviour: all three sizes continue greedily with " the euro."
- 4B and 8B show the two-hop pattern at the final " is" position: Italy is J-lens rank 1 at
  ~66-74% depth, then euro (欧元) takes over from ~77-80%. At " boot", Italy reaches rank 1 at
  ~86% in both. In 4B the logit lens misses Italy at those layers (rank 26-49); in 8B the
  logit lens catches it too.
- 1.7B answers correctly but Italy never surfaces (best J-lens rank ~250); the readout goes
  currency -> dollars/欧元. Either a shortcut or an intermediate outside the J-space.
- Qwen readouts are often Chinese (意大利 Italy, 欧元 euro, 人民币 RMB, 英镑 pound). The
  English-only rank columns here understate hits -> score with multilingual synonym sets
  in 0.5 (the repo ships assets/qwen_gloss.json.gz for glossing).
- Early layers (~first third) are punctuation/backtick noise under the J-lens, matching the
  paper's "empty early layers".
