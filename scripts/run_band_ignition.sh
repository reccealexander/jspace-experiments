#!/usr/bin/env bash
# 0.5: band structure + ignition for the Qwen3 sizes with Neuronpedia lenses
set -e
source .env && source .venv/bin/activate
for spec in 1.7B:qwen3-1.7b 4B:qwen3-4b 8B:qwen3-8b; do
  m=${spec%%:*}; d=${spec##*:}
  mkdir -p results/phase0/$d
  python -u scripts/replicate.py --model Qwen/Qwen3-$m \
    --lens lenses/neuronpedia/$d/jlens/Salesforce-wikitext/Qwen3-${m}_jacobian_lens.pt \
    --out results/phase0/$d --tasks band ignition > results/phase0/$d/band_ignition.log 2>&1
done
echo DONE > results/phase0/band_ignition.done
