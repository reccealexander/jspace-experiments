#!/usr/bin/env bash
# capped.sh <cpu_gb> <gpu_gb> <cmd...>
# Run a job so it cannot exhaust the shared Spark: a cgroup scope caps CPU-side memory
# (an OOM kills only this job, never the machine), and PyTorch's allocator is capped
# at <gpu_gb> (CUDA allocations are not charged to the cgroup on unified memory).
cpu=$1; gpu=$2; shift 2
here=$(cd "$(dirname "$0")" && pwd)
exec systemd-run --user --scope -q -p MemoryMax=${cpu}G -p MemorySwapMax=2G \
  env JSPACE_GPU_GB=$gpu PYTHONPATH="$here/capped${PYTHONPATH:+:$PYTHONPATH}" "$@"
