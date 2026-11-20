#!/usr/bin/env bash
# 0.5: swap experiments (clamped, depth 0.38-0.70) for all Qwen3 sizes
set -e
source .env && source .venv/bin/activate
run() {  # model-size dir lens
  mkdir -p results/phase0/$2
  python -u scripts/replicate.py --model Qwen/Qwen3-$1 --lens $3 --out results/phase0/$2 --tasks swaps \
    > results/phase0/$2/swaps.log 2>&1
}
run 0.6B qwen3-0.6b lenses/ours/qwen3-0.6b/lens_n466.pt
for spec in 1.7B:qwen3-1.7b 4B:qwen3-4b 8B:qwen3-8b; do
  m=${spec%%:*}; d=${spec##*:}
  run $m $d lenses/neuronpedia/$d/jlens/Salesforce-wikitext/Qwen3-${m}_jacobian_lens.pt
done
echo DONE > results/phase0/swaps.done
