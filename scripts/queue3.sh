#!/usr/bin/env bash
# Queue 3 (2026-11-27): Phase 2 follow-ups, every job memory-capped (scripts/capped.sh).
#  1. geometry confidence intervals (half-sampling over tokens + a disjoint token set)
#  2. teacher/student readout comparison, with Qwen3-32B streamed layer by layer
#  3. commit
#  4. fit the Qwen3-8B-Base lens
#  5. redo 1-2 including the 8B Base/distilled pair, commit
# Progress: results/queue3.status. Markers: results/queue3_part1.done, results/queue3.done
set -u
cd ~/mechinterp && source .env && source .venv/bin/activate
S=results/queue3.status
log() { echo "$(date '+%F %T') $*" | tee -a $S; }
commit() {  # commit <message>; only this queue's outputs
  git add scripts/capped.sh scripts/capped/sitecustomize.py scripts/streamed.py scripts/geometry_bootstrap.py \
    scripts/compare_models.py scripts/queue3.sh results/phase2/*.json results/phase2/*.log $S 2>/dev/null
  git commit -q -F - <<MSG && log "committed $(git log --oneline -1)"
$1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
MSG
}
P2=results/phase2
log "start"
log "1. geometry bootstrap"
./scripts/capped.sh 40 24 python -u scripts/geometry_bootstrap.py --specs $P2/specs.json \
  --out $P2/geometry_bootstrap.json > $P2/geometry_bootstrap.log 2>&1 || log "geometry bootstrap FAILED"
log "2. readouts (streamed)"
./scripts/capped.sh 40 24 python -u scripts/compare_models.py --specs $P2/specs.json --out_dir $P2 \
  --skip_geometry > $P2/readouts.log 2>&1 || log "readouts FAILED"
commit "Phase 2: geometry confidence intervals and streamed teacher/student readout comparison

- capped.sh: cgroup CPU-memory cap + PyTorch GPU cap for every job on the shared Spark
- streamed.py: layer-by-layer forward (exact match to full forward on 0.6B and 8B), so Qwen3-32B
  never needs to be loaded whole
- geometry_bootstrap.py: half-sampling intervals over tokens + a disjoint random token set"
echo DONE > results/queue3_part1.done
log "4. fit Qwen3-8B-Base lens"
./scripts/capped.sh 40 40 python -u scripts/fit_lens.py --model Qwen/Qwen3-8B-Base --tokenizer Qwen/Qwen3-8B \
  --n_prompts 466 --snapshots 100 200 300 466 --dim_batch 16 --compile --out_dir lenses/ours/qwen3-8b-base \
  > lenses/fit_qwen3-8b-base.stdout 2>&1 && log "8B-Base lens done" || log "8B-Base fit FAILED"
if [ -f lenses/ours/qwen3-8b-base/lens_n466.pt ]; then
  log "5. bootstrap + readouts including 8B-Base"
  ./scripts/capped.sh 40 24 python -u scripts/geometry_bootstrap.py --specs $P2/specs_with_8b_base.json \
    --out $P2/geometry_bootstrap_with_8b_base.json > $P2/geometry_bootstrap_with_8b_base.log 2>&1 || log "bootstrap(8B) FAILED"
  ./scripts/capped.sh 40 24 python -u scripts/compare_models.py --specs $P2/specs_with_8b_base.json --out_dir $P2 \
    --skip_geometry > $P2/readouts_with_8b_base.log 2>&1 || log "readouts(8B) FAILED"
  commit "Phase 2: add the Qwen3-8B Base/distilled pair (lens fit, bootstrap, readouts)"
fi
echo DONE > results/queue3.done
log "end"
