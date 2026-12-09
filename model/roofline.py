# import argparse, csv

# GPU = {"bw": 300e9, "flops": 121e12}                  # NVIDIA L4, BF16 dense
# M = {"params": 8.03e9, "weight_bytes": 16.06e9,        # Llama-3.1-8B; confirm both
#      "layers": 32, "kv_heads": 8, "head_dim": 128, "dtype_bytes": 2}

# KV_PER_TOKEN = 2 * M["layers"] * M["kv_heads"] * M["head_dim"] * M["dtype_bytes"]

# def decode_step(batch, avg_ctx):
#     return (M["weight_bytes"] + batch * avg_ctx * KV_PER_TOKEN) / GPU["bw"]

# def prefill_floor(prompt_len):
#     return 2 * M["params"] * prompt_len / GPU["flops"]

# if __name__ == "__main__":
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--kv-tokens", type=int, default=26_000)
#     args = ap.parse_args()
#     max_batch = args.kv_tokens // (512 + 256)
#     rows = []
#     for c in [1, 2, 4, 8, 16, 32, 48, 64, 128]:
#         b = min(c, max_batch)          # requests beyond the KV limit wait in the queue
#         t = decode_step(b, 640)
#         rows.append({"concurrency": c, "running_batch": b,
#                      "tpot_ms": round(t * 1e3, 1), "tok_per_s": round(b / t)})
#     with open("model/predictions.csv", "w", newline="") as f:
#         w = csv.DictWriter(f, fieldnames=rows[0].keys())
#         w.writeheader(); w.writerows(rows)
#     print(f"KV bytes/token: {KV_PER_TOKEN:,}  critical intensity: {GPU['flops']/GPU['bw']:.0f}")
#     for r in rows: print(r)
#     for p in [128, 512, 2048]:
#         print(f"TTFT floor @ {p} tokens: {prefill_floor(p) * 1e3:.0f} ms")
