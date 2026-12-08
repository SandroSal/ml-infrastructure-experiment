#!/usr/bin/env bash
{ python -c "import vllm; print('vllm', vllm.__version__)"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  date -u; } > results/env.txt
