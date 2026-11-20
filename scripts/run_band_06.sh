#!/usr/bin/env bash
# 0.5 (cont.): standardized-CKA band rerun for all sizes, plus 0.6B band+ignition+eval
set -e
source .env && source .venv/bin/activate
mkdir -p results/phase0/qwen3-0.6b
python -u scripts/replicate.py --model Qwen/Qwen3-0.6B --lens lenses/ours/qwen3-0.6b/lens_n466.pt \
  --out results/phase0/qwen3-0.6b --tasks band ignition > results/phase0/qwen3-0.6b/band_ignition.log 2>&1
python -u scripts/compare_lenses.py --model Qwen/Qwen3-0.6B --ref lenses/ours/qwen3-0.6b/lens_n466.pt \
  --lenses lenses/ours/qwen3-0.6b/lens_n100.pt --heldout_n 10 --out results/phase0/compare_qwen3-0.6b.json \
  > results/phase0/compare_qwen3-0.6b.txt 2>&1
for spec in 1.7B:qwen3-1.7b 4B:qwen3-4b 8B:qwen3-8b; do
  m=${spec%%:*}; d=${spec##*:}
  python -u scripts/replicate.py --model Qwen/Qwen3-$m \
    --lens lenses/neuronpedia/$d/jlens/Salesforce-wikitext/Qwen3-${m}_jacobian_lens.pt \
    --out results/phase0/$d --tasks band > results/phase0/$d/band_std.log 2>&1
done
echo DONE > results/phase0/band_06.done
