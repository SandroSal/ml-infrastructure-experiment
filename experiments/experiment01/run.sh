#!/usr/bin/env bash
set -euo pipefail
scripts/telemetry.sh exp1 & TPID=$!
scripts/benchmark.sh 8 512 256 warmup            # discarded
for C in 1 2 4 8 16 32 48 64 128; do
  for R in 1 2 3; do scripts/benchmark.sh "$C" 512 256 exp1; done
done
kill "$TPID"
