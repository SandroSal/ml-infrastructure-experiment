#!/usr/bin/env bash
# usage: scripts/telemetry.sh <tag> &    (stop it with kill)
TAG=$1; mkdir -p "results/$TAG"
nvidia-smi dmon -s pucm -d 1 -o T > "results/$TAG/gpu_dmon.log" &
trap 'kill $(jobs -p) 2>/dev/null; exit' INT TERM
while true; do
  curl -s localhost:8000/metrics \
    | grep -E '^vllm:(kv_cache_usage|gpu_cache_usage|num_requests_running|num_requests_waiting|num_preemptions)' \
    | sed "s/^/$(date +%s) /" >> "results/$TAG/vllm_metrics.log"
  sleep 1
done
