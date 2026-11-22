#!/usr/bin/env bash
# Phase 1c on Qwen3-8B, retrying if the shared GPU is momentarily out of memory at load time
source .env && source .venv/bin/activate
for attempt in 1 2 3 4 5 6; do
  python -u scripts/linearity_radius.py --model Qwen/Qwen3-8B \
    --lens lenses/neuronpedia/qwen3-8b/jlens/Salesforce-wikitext/Qwen3-8B_jacobian_lens.pt \
    --out results/phase1/1c_qwen3-8b.json > results/phase1/1c_qwen3-8b.log 2>&1 && { echo DONE > results/phase1/1c.done; exit 0; }
  grep -q "out of memory" results/phase1/1c_qwen3-8b.log || exit 1
  echo "attempt $attempt: OOM, retrying in 5 min" >> results/phase1/1c_qwen3-8b.retries
  sleep 300
done
exit 1
