#!/usr/bin/env bash
# usage: scripts/bench.sh <concurrency> <input_len> <output_len> <tag>
set -euo pipefail
C=$1; IN=$2; OUT=$3; TAG=$4
if [ "$C" -eq 1 ] && [ "$OUT" -ge 512 ]; then N=10
else N=$(( C * 10 > 30 ? C * 10 : 30 )); fi
mkdir -p "results/$TAG"
vllm bench serve --model meta-llama/Llama-3.1-8B \
  --dataset-name random --random-input-len "$IN" --random-output-len "$OUT" --ignore-eos \
  --max-concurrency "$C" --num-prompts "$N" \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
  --save-result --result-dir "results/$TAG" \
  --result-filename "c${C}_in${IN}_out${OUT}_$(date +%H%M%S).json"
