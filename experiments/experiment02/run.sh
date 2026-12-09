#!/usr/bin/env bash
set -euo pipefail
scripts/telemetry.sh exp2 & TPID=$!
trap 'kill "$TPID" 2>/dev/null' EXIT
scripts/benchmark.sh 8 512 256 warmup          # discarded
for W in "2048 64" "512 512" "128 1024"; do
  set -- $W
  for C in 1 8; do
    for R in 1 2 3; do
      echo ">>> in=$1 out=$2, concurrency $C, run $R/3, $(date +%H:%M)"
      scripts/benchmark.sh "$C" "$1" "$2" exp2
    done
  done
done
