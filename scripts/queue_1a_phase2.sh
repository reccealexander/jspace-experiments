#!/usr/bin/env bash
# Chained queue (2026-11-22): Phase 1a on Qwen3-4B and 8B, then Phase 2 cross-model
# comparisons, then commit; then fit the Qwen3-8B-Base lens.
# Progress: results/queue2.status. Done markers: results/queue2.done, results/queue2_fit8b.done
set -u
cd ~/mechinterp && source .env && source .venv/bin/activate
STATUS=results/queue2.status
log() { echo "$(date '+%F %T') $*" | tee -a $STATUS; }

wait_mem() {  # wait until MemAvailable >= $1 GB (the Spark's GPU memory is shared with RAM)
  while [ "$(awk '/MemAvailable/ {print int($2/1e6)}' /proc/meminfo)" -lt "$1" ]; do
    log "waiting for ${1} GB available"; sleep 300
  done
}

run_retry() {  # run_retry <logfile> <mem_gb> <cmd...>: retry on CUDA OOM at load time
  local logf=$1 mem=$2; shift 2
  for attempt in 1 2 3 4 5 6; do
    wait_mem "$mem"
    "$@" > "$logf" 2>&1 && return 0
    grep -q "out of memory" "$logf" || { log "FAILED (not OOM): $logf"; return 1; }
    log "OOM on attempt $attempt: $logf; retrying in 5 min"; sleep 300
  done
  return 1
}

NP=lenses/neuronpedia
log "start"
mkdir -p results/phase1 results/phase2
for spec in 4B:qwen3-4b:30 8B:qwen3-8b:48; do
  IFS=: read m d mem <<< "$spec"
  log "1a $d"
  run_retry results/phase1/1a_$d.log $mem python -u scripts/interaction_lens.py --model Qwen/Qwen3-$m \
    --lens $NP/$d/jlens/Salesforce-wikitext/Qwen3-${m}_jacobian_lens.pt --out results/phase1/1a_$d.json \
    || log "1a $d failed"
done
log "phase 2 comparisons"
python -u scripts/compare_models.py --specs results/phase2/specs.json --out_dir results/phase2 \
  > results/phase2/compare.log 2>&1 || log "phase 2 failed"

log "commit"
git add scripts/interaction_lens.py scripts/compare_models.py scripts/queue_1a_phase2.sh results/phase2/specs.json \
  results/phase2/geometry.json results/phase2/readouts.json results/phase2/compare.log \
  results/phase1/1a_qwen3-4b.json results/phase1/1a_qwen3-4b.log results/phase1/1a_qwen3-8b.json \
  results/phase1/1a_qwen3-8b.log results/queue2.status 2>/dev/null
git commit -q -m "Phase 1a (interaction lens, 4B/8B) and Phase 2 cross-model comparisons (queued run)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && log "committed $(git log --oneline -1)"
echo DONE > results/queue2.done

log "fit Qwen3-8B-Base lens"
wait_mem 40
python -u scripts/fit_lens.py --model Qwen/Qwen3-8B-Base --tokenizer Qwen/Qwen3-8B --n_prompts 466 \
  --snapshots 100 200 300 466 --dim_batch 16 --compile --out_dir lenses/ours/qwen3-8b-base \
  > lenses/fit_qwen3-8b-base.stdout 2>&1 && log "8B-Base lens done" || log "8B-Base fit failed"
echo DONE > results/queue2_fit8b.done
