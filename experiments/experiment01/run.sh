#!/usr/bin/env bash
set -euo pipefail
scripts/telemetry.sh exp1 & TPID=$!
trap 'kill "$TPID" 2>/dev/null' EXIT          # stops telemetry even if a run fails
scripts/benchmark.sh 8 512 256 warmup          # discarded
for C in 1 2 4 8 16 32 48 64 128; do
  for R in 1 2 3; do
    echo ">>> concurrency $C, run $R/3, $(date +%H:%M)"
    scripts/benchmark.sh "$C" 512 256 exp1
  done
done
