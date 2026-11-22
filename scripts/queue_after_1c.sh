#!/usr/bin/env bash
# Runs after the gloss build and Phase 1c finish:
#  1. rescore lens evals with the Qwen3 gloss (all sizes)
#  2. Phase 2 prep: download Qwen3-32B (teacher), its Neuronpedia lens, the 14B lens, and
#     the -Base students; fit J-lenses for Qwen3-1.7B-Base and Qwen3-4B-Base
set -e
source .env && source .venv/bin/activate
until grep -q EXIT results/gloss_build.log 2>/dev/null; do sleep 60; done
for spec in 0.6B:qwen3-0.6b:lenses/ours/qwen3-0.6b/lens_n466.pt \
            1.7B:qwen3-1.7b:lenses/neuronpedia/qwen3-1.7b/jlens/Salesforce-wikitext/Qwen3-1.7B_jacobian_lens.pt \
            4B:qwen3-4b:lenses/neuronpedia/qwen3-4b/jlens/Salesforce-wikitext/Qwen3-4B_jacobian_lens.pt \
            8B:qwen3-8b:lenses/neuronpedia/qwen3-8b/jlens/Salesforce-wikitext/Qwen3-8B_jacobian_lens.pt; do
  IFS=: read m d lens <<< $spec
  python -u scripts/compare_lenses.py --model Qwen/Qwen3-$m --ref $lens --heldout_n 5 \
    --gloss results/gloss/qwen3_gloss.json --out results/phase0/lenseval_gloss_$d.json \
    > results/phase0/lenseval_gloss_$d.txt 2>&1
done
hf download Qwen/Qwen3-32B > /dev/null
for m in 1.7B 4B 8B; do hf download Qwen/Qwen3-$m-Base > /dev/null; done
hf download neuronpedia/jacobian-lens qwen3-32b/jlens/Salesforce-wikitext/Qwen3-32B_jacobian_lens.pt \
  qwen3-14b/jlens/Salesforce-wikitext/Qwen3-14B_jacobian_lens.pt --local-dir lenses/neuronpedia > /dev/null
until [ -f results/phase1/1c.done ]; do sleep 60; done
for m in 1.7B 4B; do
  d=qwen3-$(echo $m | tr A-Z a-z)-base
  python -u scripts/fit_lens.py --model Qwen/Qwen3-$m-Base --tokenizer Qwen/Qwen3-$m --n_prompts 466 \
    --snapshots 100 466 --dim_batch 128 --compile --out_dir lenses/ours/$d > lenses/fit_$d.stdout 2>&1
done
echo DONE > results/queue_after_1c.done
