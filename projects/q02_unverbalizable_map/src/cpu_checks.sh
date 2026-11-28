#!/usr/bin/env bash
# CPU checks on real small models (run from ~/mechinterp; every process goes through cpu_run.sh).
set -u
P=projects/q02_unverbalizable_map
L=$P/results/cpucheck
mkdir -p $L
projects/_infra/cpu_run.sh 4 python -m pytest $P/tests -q > $L/pytest.log 2>&1
for s in A B C; do
  projects/_infra/cpu_run.sh 16 python $P/src/run.py --config $P/configs/cpu/${s}_cpu06.yaml > $L/${s}_cpu06.log 2>&1
done
projects/_infra/cpu_run.sh 4 python $P/src/download.py --what nla17b > $L/download17.log 2>&1
projects/_infra/cpu_run.sh 16 python $P/src/run.py --config $P/configs/cpu/A_cpu17_nla.yaml > $L/A_cpu17_nla.log 2>&1
echo finished > $L/ALL_DONE
