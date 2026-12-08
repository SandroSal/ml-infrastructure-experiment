#!/usr/bin/env bash
# usage: scripts/serve.sh [gpu_memory_utilization]   (default 0.90)
set -euo pipefail
UTIL=${1:-0.90}
mkdir -p results
vllm serve meta-llama/Llama-3.1-8B \
  --max-model-len 4096 \
  --no-enable-prefix-caching \
  --gpu-memory-utilization "$UTIL" 2>&1 | tee "results/server_util${UTIL}.log"
