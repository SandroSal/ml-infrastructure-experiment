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

While the weights (16.06GB) are read once and shared by the whole batch, each request's history is its own. According to the NVIDIA's L4 spec sheet, the GPU's memory is 24GB, with a GPU memory bandwidth of 300GB/s (This is a theoretical peak. In practice it is likely lower), and a maximum compute speed of 121 TFLOPs per second.

The table below shows the predicted performance as the number of concurrent requests grows.

| Requests in Batch | Requests running | KV read per step | Weights read per step | Total read per step | TPOT floor | Throughput ceiling |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 0.08 GB | 16.06 GB | 16.14 GB | 54ms (`16.14GB/300GB/s`) | 19 tok/s |
| 2 | 2 | 0.17 GB | 16.06 GB | 16.23 GB | 54ms | 37 tok/s |
| 4 | 4 | 0.34 GB | 16.06 GB | 16.4 GB | 55ms | 73 tok/s |
| 8 | 8 | 0.67 GB | 16.06 GB | 16.73 GB | 56ms | 143 tok/s |
| 16 | 16 | 1.34 GB | 16.06 GB | 17.4 GB | 58ms | 276 tok/s |
| 32 | 32 | 2.68 GB | 16.06 GB | 18.75 GB | 62ms | 512 tok/s |
| 48 | 48 | 4.03 GB | 16.06 GB | 20.09 GB | 67ms | 717 tok/s |
| 64 | 48 | 4.03 GB | 16.06 GB | 20.09 GB | 67ms | 717 tok/s |
| 128 | 48 | 4.03 GB | 16.06 GB | 20.09 GB | 67ms | 717 tok/s |



In the decode step, each weight (2 bytes in BF16) is read from memory once and used for 2 FLOPs (one multiply, one add) for every request in the batch. Thus, the arithmetic intensity comes out to be (2 × B) ÷ 2 = B FLOPs per byte: 1 for a single request, about 40 for a batch of 40.

The L4 maxes out at 121 TFLOPS with 300 GB/s of memory bandwidth, so its critical intensity is about 403: in the time it reads one byte, it could do 403 calculations. Below that, the compute units sit idle waiting for memory. Since our batch can't grow past ~48 (see below), we stay far below 403 and remain memory-bandwidth-bound throughout.

We give vLLM 90% of GPU memory (`--gpu-memory-utilization 0.90`): 0.90 × 24 GB = 21.6 GB. From that budget, the weights take 16.06 GB, and we assume vLLM needs ~1.5 GB of working memory. That leaves **~4.0 GB** for the **KV cache**. Based on the above table, we expect to reach that limit right as the batch size reaches 48.

In a second run, we give vLLM only 80% of GPU memory (`--gpu-memory-utilization 0.80`): 0.80 × 24 GB = 19.2 GB. Accounting for the weights (16.06 GB) and vLLM working memory (1.5 GB) leaves **~1.6 GB** for the **KV cache**. We expect to reach that limit around a batch size of 20.


**Hypothesis:** Decode is limited by memory bandwidth, not compute. Each step reads the ~ 16 GB of weights once for the whole batch, so adding more user requests should cost almost nothing. Throughput should rise almost linearly while TPOT (Time Per Output Token) stays roughly the same. However, this holds until one of two limits is reached: The batch gets large enough that we become compute-bound (~403 requests), or the KV cache fills up. As calculated above, we anticipate to run out of KV Cache at a batch size of around 48. We anticipate for throughput to level off and TPOT to stay flat. We also expect TTFT (Time To First Token) to sharply increase, as some requests have to wait in queue.

**Predictions** (`python model/roofline.py`, KV capacity 26,112 tokens):
- 1 request: TPOT ≥ 54ms
- 48 requests: TPOT ≥ 67ms
- Knee near 48 concurrent requests
- Beyond the knee: flat throughput, flat TPOT, sharply rising TTFT, requests waiting in the queue
- At `--gpu-memory-utilization 0.80`: the knee drops to ~20 requests
