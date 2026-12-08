#!/usr/bin/env bash
# usage: scripts/serve.sh [gpu_memory_utilization]   (default 0.90)
# Run from the repo folder.
set -euo pipefail
UTIL=${1:-0.90}
mkdir -p results
"$(dirname "$0")/env.sh"                 # records vLLM version, GPU and driver first
# The PyTorch template's CUDA compiler doesn't match the CUDA 13 headers vLLM installs,
# so FlashInfer's sampling kernel fails to build. Use vLLM's built-in sampler instead.
export VLLM_USE_FLASHINFER_SAMPLER=0
vllm serve meta-llama/Llama-3.1-8B \
  --max-model-len 4096 \
  --no-enable-prefix-caching \
  --gpu-memory-utilization "$UTIL" 2>&1 | tee "results/server_util${UTIL}.log"
  
