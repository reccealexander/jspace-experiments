#!/usr/bin/env bash
# Phase 1c: linearity radius on Qwen3-4B and 8B (fp32, eager attention)
set -e
source .env && source .venv/bin/activate
for spec in 4B:qwen3-4b 8B:qwen3-8b; do
  m=${spec%%:*}; d=${spec##*:}
  python -u scripts/linearity_radius.py --model Qwen/Qwen3-$m \
    --lens lenses/neuronpedia/$d/jlens/Salesforce-wikitext/Qwen3-${m}_jacobian_lens.pt \
    --out results/phase1/1c_$d.json > results/phase1/1c_$d.log 2>&1
done
echo DONE > results/phase1/1c.done
