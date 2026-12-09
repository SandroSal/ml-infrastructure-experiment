# Experiment 1: concurrency sweep
Llama-3.1-8B (BF16) on NVIDIA L4, vLLM 0.35.0, 512 input / 256 output tokens

**Setup:**
In order to make the experiment reproducible, we hardcode the size of the input tokens and the output tokens, respectively: 512 input tokens, 256 output tokens. As the model runs, the cache for each prompt will grow from 512 to 768 with each passing step. The average value between the two is around 640 tokens.

For each token that we need to store in the KV cache, we assume roughly 131KB. Calculated as follows:
`2 x 32 x 8 x 128 x 2B = 131,072B`

| Factor | Value | Details |
| --- | --- | --- |
| Key and Value pair | 2 | Two things stored per token: a key and a value |
| Layers | 32 | Number of layers in the model. Each layer keeps its own keys and values |
| KV heads | 8 | Llama-3.1-8B has 32 attention heads, but they share 8 sets of keys and values (grouped-query attention), which shrinks the cache 4× |
| Head dimension | 128 | Each key or value is a list of 128 numbers |
| Bytes per number | 2 | The model runs in BF16, a 16-bit (2-byte) number format |

 _*Specs from Llama-3.1-8B/config.json_


With an average of 640 tokens per user request, and around 131KB per token, we expect 84MB (`640 x 131KB`) per step per request.

While the weights (16.06GB) are read once and shared by the whole batch, each request's history is its own. According to the NVIDIA's L4 spec sheet, the GPUs memory is 24GB, with a GPU memory bandwidth of 300GB/s (This is a theoretical peak. In practice it is likely lower).

| Requests in Batch | KV read per step | Weights read per step | Total read per step | TPOT floor |
| --- | --- | --- | --- | --- |
| 1 | 0.08 GB | 16.06 GB | 16.14 GB | 54ms (`16.14GB/300GB/s`) |
| 16 | 1.28 GB | 16.06 GB | 17.34 GB | 58ms |
| 32 | 2.56 GB | 16.06 GB | 18.62 GB | 62ms |


In the decode step, we assume 2 FLOPs (one multiply, one add), per token. Since we deal with 16-bit-float numbers, each token is 2 Bytes. Thus, the arithmetic intensity comes out to be 1 operation per Byte.






Since we won't be compute bound XYZ, we assume kv-cache filling up. 

Past that point, throughput should level off and TPOT should start to climb.

-- add 48 batch into table



**Hypothesis:** Decode is limited by memory bandwidth, not compute. Each step reads the ~ 16 GB of weights once for the whole batch, so adding more user requests should cost almost nothing. Throughput should rise almost linearly while TPOT (Time Per Output Token) stays roughly the same. However, that holds only up to a limit. Either the batch gets large enough that we become compute-bound, or the KV cache for all the requests fills up GPU memory.


**Predictions** (`python model/roofline.py`, KV capacity 26,112 tokens):
- 1 request: TPOT ≥ 53.8 ms, throughput ≤ 19 tok/s
- 32 requests: TPOT ≥ 62.5 ms, throughput ≤ 512 tok/s
- Knee near 34 concurrent requests (26,112 KV tokens ÷ 768 tokens per request),
  peak ≤ ~540 tok/s
- Beyond the knee: flat throughput, sharply rising TTFT, requests waiting in the queue
- At --gpu-memory-utilization 0.80: the knee drops to ~10 requests

**Already measured before running:** the KV cache came out at 26,112 tokens, ~21% below
my 33,000 estimate. vLLM reserved ~2 GiB for activations and CUDA graphs, more than the
~1–1.5 GB I assumed.

**If I'm wrong, the likely reasons:** measured throughput below these bounds (kernel
efficiency, scheduling overhead); a knee far from 34 would point to a limit other than
KV capacity, such as the scheduler or preemption.
