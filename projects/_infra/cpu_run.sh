#!/usr/bin/env bash
# cpu_run.sh <gb> <cmd...>
# CPU-only, memory-capped runner for project infrastructure work on the shared Spark.
#   <gb> <= 4  -> one of 3 "light" slots
#   <gb> <= 16 -> the single "heavy" slot
# The GPU is hidden, BLAS/torch are limited to 4 threads, and the run waits for a free slot.
set -u
gb=${1:?usage: cpu_run.sh <gb> <cmd...>}; shift
if [ "$gb" -gt 16 ]; then echo "cpu_run.sh: max 16 GB" >&2; exit 2; fi
cd "$HOME/mechinterp" || exit 1
# shellcheck disable=SC1091
set +u; source .env; source .venv/bin/activate; set -u
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
       TOKENIZERS_PARALLELISM=false PYTHONPATH="$HOME/mechinterp${PYTHONPATH:+:$PYTHONPATH}"
if [ "$gb" -le 4 ]; then kind=light; slots=3; else kind=heavy; slots=1; fi
waited=0
while :; do
  for i in $(seq 1 $slots); do
    lock=/tmp/jspace-cpu-$kind.$i.lock
    exec 9>"$lock"
    if flock -n 9; then
      [ $waited -gt 0 ] && echo "cpu_run.sh: got $kind slot $i after ${waited}s" >&2
      scripts/capped.sh "$gb" 0 "$@"
      rc=$?
      exec 9>&-
      exit $rc
    fi
    exec 9>&-
  done
  sleep 5; waited=$((waited + 5))
done
