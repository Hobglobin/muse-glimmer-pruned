#!/usr/bin/env bash
# Sparsity research pipeline (HF bf16 + llama.cpp). Resumable: finished stages leave logs/steps/<name>.done.
set -uo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
mkdir -p logs/steps results
step() {
  local name=$1; shift
  if [ -f logs/steps/$name.done ]; then echo "[$(date +%T)] skip $name"; return 0; fi
  echo "[$(date +%T)] START $name: $*"
  local t0=$(date +%s)
  if "$@" > logs/$name.log 2>&1; then
    touch logs/steps/$name.done; echo "[$(date +%T)] DONE  $name ($(( ($(date +%s) - t0) / 60 )) min)"
  else
    echo "[$(date +%T)] FAILED $name -- see logs/$name.log"; tail -15 logs/$name.log; exit 1
  fi
}
step baseline_hf   $PY scripts/bench_baseline.py --refs --ref-max-new 256 --configs A
step baseline_q4   $PY scripts/bench_llamacpp.py
step profile       $PY scripts/profile_acts.py
step oracle        $PY scripts/agreement.py --mode oracle
step hot_offload  $PY scripts/agreement.py --mode static --hot 0.21,0.56,0.90 --skip-layers 41,24,6 --tag _offload
step routing32     $PY scripts/build_routing.py --experts 32
step sweep32       $PY scripts/agreement.py --mode router --routing results/routing_E32.pt --top 4,8,12,16,24 --tag _E32
step hotroute32  $PY scripts/agreement.py --mode static_router --hot 0.21,0.56 --top 2,4,8 --routing results/routing_E32.pt --tag _offload_E32
step spec32        $PY scripts/spec.py --routing results/routing_E32.pt --top 8,16 --blocks 2,4,8 --per-cat 2
step routing16     $PY scripts/build_routing.py --experts 16
step sweep16       $PY scripts/agreement.py --mode router --routing results/routing_E16.pt --top 2,4,6,8,12 --tag _E16
step routing64     $PY scripts/build_routing.py --experts 64
step sweep64       $PY scripts/agreement.py --mode router --routing results/routing_E64.pt --top 8,16,24,32,48 --tag _E64
echo "[$(date +%T)] pipeline finished"
