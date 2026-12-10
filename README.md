# What limits LLM serving on a single GPU?

A small, reproducible study of Llama-3.1-8B served with vLLM on one NVIDIA L4. Before measuring
anything, I predicted the hardware limits from first principles (a memory-bandwidth roofline and a
KV cache budget), then tested those predictions with controlled benchmarks.

## TL;DR

1. **Decode is memory-bandwidth-bound, and close to the hardware limit.** With one request, each
   token took 59.4 ms against a predicted floor of 53.8 ms: an effective ~272 GB/s, or **~91% of the
   L4's 300 GB/s memory-bandwidth peak**.
2. **The KV cache, not compute, sets the knee.** Throughput stopped scaling at **~36 requests running
   concurrently**, lower than the 48 I estimated from spec-sheet memory, but within the 34–41 implied by
   vLLM's actual KV cache size. Reducing the KV Cache headroom to 80% (`--gpu-memory-utilization 0.80`)
   moved the knee to ~11. Compute was never the bottleneck: decode's arithmetic intensity stayed below
   ~40 FLOPs/byte, far under the L4's ~403 maximum.
3. **New requests slow down running ones.** Throughput topped out at about half of what my model predicted.
   About half of that gap comes from fewer requests fitting in memory than I estimated (see below), and the
   GPU not reaching its theoretical bandwidth. The other half is likely due to GPU slowdown when new prompts
   get loaded from the queue (prefilling a new prompt is compute-bound and makes the whole step take longer).

## Setup

| | |
| --- | --- |
| GPU | NVIDIA L4: 24 GB GDDR6, 300 GB/s, 121 TFLOPS BF16 (dense) |
| Model | Llama-3.1-8B (base), BF16, 16.06 GB of weights |
| Engine | vLLM 0.35.0, driver 595.112.07, RunPod PyTorch 2.8.0 template |
| Server flags | `--max-model-len 4096 --no-enable-prefix-caching --gpu-memory-utilization 0.90` |
| Workload | `vllm bench serve`, random prompts, exactly 512 input / 256 output tokens (`--ignore-eos`) |
| Method | 1 warmup run, then 3 runs per configuration; median reported (repeats agreed within 1%) |

The model's shape comes from its `config.json`, and its parameter count checks out three ways (config,
my own arithmetic, and vLLM's load log of 15.0 GiB).

## Predictions (made before the benchmark)

**Bytes per decode step.** Each step reads every weight once, shared by the whole batch, plus each
request's own KV cache:

- KV cache per token: 2 (key, value) × 32 layers × 8 KV heads × 128 dims × 2 bytes = **131,072 B**
- Average context during a request: 512 → 768 tokens, ~640 on average, so **~84 MB** of KV read per request per step
- TPOT floor = (16.06 GB + B × 84 MB) ÷ 300 GB/s; throughput ceiling = B ÷ TPOT floor

**Why not compute-bound.** Each 2-byte weight is used for 2 FLOPs per request, so arithmetic intensity
≈ B FLOPs/byte. The L4's critical intensity is 121 TFLOPS ÷ 300 GB/s ≈ **403**. Decode would need a
batch of ~400 to become compute-bound.

**Where the knee should be.** vLLM's budget is 0.90 × 24 GB = 21.6 GB. Minus 16.06 GB of weights and
an assumed ~1.5 GB of working memory, that leaves ~4.0 GB for the KV cache: **~48 requests**.

**Knee at reduced KV Cache.** With `--gpu-memory-utilization 0.80`, the budget drops to 19.2 GB, leaving 
~1.6 GB for the KV cache: knee expected at **~20 requests**.

| Concurrency | Running | KV read/step | Total read/step | TPOT floor | Throughput ceiling |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 0.08 GB | 16.14 GB | 53.8 ms | 19 tok/s |
| 8 | 8 | 0.67 GB | 16.73 GB | 55.8 ms | 143 tok/s |
| 16 | 16 | 1.34 GB | 17.40 GB | 58.0 ms | 276 tok/s |
| 32 | 32 | 2.68 GB | 18.74 GB | 62.5 ms | 512 tok/s |
| 48+ | 48 | 4.03 GB | 20.09 GB | 67.0 ms | 717 tok/s |

## Experiment 1: concurrency sweep

| Concurrency | Output tok/s | TPOT p50 | Predicted TPOT floor | Floor as % of measured | Requests Running together* | TTFT p99 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 16.7 | 59.4 ms | 53.8 ms | 91% | 1.0 | 0.19 s |
| 2 | 31.8 | 61.8 ms | 54.1 ms | 88% | 2.0 | 0.42 s |
| 4 | 61.7 | 62.5 ms | 54.7 ms | 88% | 3.9 | 0.69 s |
| 8 | 116.6 | 65.1 ms | 55.8 ms | 86% | 7.6 | 1.2 s |
| 16 | 209.5 | 71.3 ms | 58.0 ms | 81% | 14.9 | 2.3 s |
| 32 | 337.1 | 89.1 ms | 62.5 ms | 70% | 30.0 | 4.5 s |
| 48 | 349.8 | 100.8 ms | — | — | 35.3 | 25.6 s |
| 64 | 353.8 | 100.9 ms | — | — | 35.7 | 30.4 s |
| 128 | 352.9 | 101.3 ms | — | — | 35.8 | 81.3 s |

\*Requests actually running together = throughput × TPOT.

<img src="figures/exp1_throughput.png" alt="Experiment 1 - Throughput Graph" width="410"> <img src="figures/exp1_running_batch.png" alt="Experiment 1 - Concurrent Requests Graph" width="410">

### What happened, and why

**The knee is where the KV cache fills.** The running batch climbs with concurrency, then flattens at
~36. This is lower than my predicted 48 concurrent requests. Looking at the server's startup log, we find
that vLLM reported a KV cache of **26,112 tokens (~3.2 GiB)**, less than my ~4.0 GB estimate: its working
memory (activations, CUDA graphs) took ~2.1 GiB, not 1.5 GB. Revised knee: 26,112 ÷ 768 to 26,112 ÷ 640 = 
**~34–41 requests**.
Telemetry shows the mechanism: KV cache usage reached 100%, up to 115 requests waited in the queue, and 
vLLM preempted (paused and later recomputed) requests 2,307 times. Past the knee, extra requests don't 
make the GPU busier; they wait: p99 time to first token jumps from 4.5s at 32 requests to 25.6s at 48.

**Reducing the cache moves the knee.** Restarting with `--gpu-memory-utilization 0.80` removes ~2.25 GiB
of KV cache. Again, I underestimated vLLM's working memory. The same ~0.6 GB error matters far more when 
the cache is small. 
Revised knee: 8,192 ÷ 768 to 8,192 ÷ 640 = **~10–13 requests**.

**Decode is memory-bandwidth-bound throughout.** At one request, the measured 59.4 ms per token is 91% of
the bandwidth floor and ~450× slower than the compute time for the same work (~0.13 ms). Arithmetic
intensity never exceeded ~36 FLOPs/byte against a critical intensity of ~403.

**Why throughput is half the prediction.**
- My model prediction (48 requests running):	717 tok/s
- Corrected to the ~36 that actually fit:	566 tok/s
- At the 91% of peak bandwidth measured with one request: ~515 tok/s
- Measured:	~350 tok/s

There is a gap of 367 tok/s between my prediction and what was measured. About 151 tok/s is due to my incorrect KV cache assumption. Another 51 tok/s is due to the hardware not reaching its theoretical bandwidth limit. That leaves a remaining gap of 165 tok/s. My explanation: when vLLM lets in a request from the queue, it processes that request's prompt in the same step as everyone else's generation. Prefilling a prompt is compute-bound and takes much longer than the running requests' decode work, so those occasional steps take ~320 ms instead of ~65 ms. Since it's all one step, every running request has to wait for the new prompt to be processed.

## Limitations

- **One GPU, one model, one engine version.** The L4's small memory makes the KV limit unusually tight.
- **Synthetic prompts.** Random tokens of fixed length; real traffic varies in length.
- **Closed-loop load.** Each concurrency level starts with all requests at once, so below the knee
  p99 TTFT mostly reflects that initial burst. Median TTFT is the fairer comparison there.
- **Client on the same machine** as the server.
- **Peak hardware numbers.** The predictions use spec-sheet peaks, which real kernels don't reach.

## Reproduce

```bash
# On a GPU machine (from the repo folder):
scripts/serve.sh                          # starts vLLM, records versions, logs the KV cache size
experiments/01_concurrency/run.sh         # ~2.5 h on an L4
# Reduced-memory check: restart with scripts/serve.sh 0.80, then
for C in 8 16 32 64; do for R in 1 2 3; do scripts/benchmark.sh $C 512 256 exp1_util080; done; done

# On a laptop, after copying results/:
python3 analysis/plots.py                 # summary table, results/exp1_summary.csv, figures/
```

**In progress:** Experiment 2 compares prefill-heavy and decode-heavy workloads; data is collected and the write-up is coming.
