#!/usr/bin/env python3
"""Analyze Experiment 1 (concurrency sweep) and draw its figures.

Usage (from the repo folder, on your laptop after unpacking the results):
    python3 analysis/plots.py              # full analysis
    python3 analysis/plots.py --skip-080   # only the main 0.90 sweep

Reads:
    results/exp1/*.json              one vllm bench serve result per run
    results/exp1_util080/*.json      optional: the --gpu-memory-utilization 0.80 runs
    results/exp1/vllm_metrics.log    telemetry from scripts/telemetry.sh
    results/server_util0.90.log      startup log (KV cache size), if present
    model/predictions.csv            committed roofline predictions

Writes:
    figures/exp1_*.png               five figures for the README
    results/exp1_summary.csv         the numbers behind them
Needs: matplotlib (pip install matplotlib)
"""
import argparse, csv, glob, json, os, re, statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

# Colors: validated categorical slots 1-3 plus neutral inks (see the dataviz palette).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BAND = "#f0f0f0"
OUT_TOKENS = 256                 # Experiment 1: 512 input / 256 output tokens
TOKENS_FULL, TOKENS_AVG = 768, 640
REPEATS = 3
LEVELS = [1, 2, 4, 8, 16, 32, 48, 64, 128]      # experiments/01_concurrency/run.sh
LEVELS_080 = [8, 16, 32, 64]                     # the --gpu-memory-utilization 0.80 runs

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150,
    "lines.linewidth": 2, "legend.frameon": False,
})


REQUIRED_KEYS = ["max_concurrency", "num_prompts", "completed", "failed", "total_output_tokens",
                 "output_throughput", "median_tpot_ms", "median_itl_ms", "p99_itl_ms",
                 "median_ttft_ms", "p99_ttft_ms"]


def load_runs(folder, expected_levels, problems):
    """Group result JSONs by concurrency. Every problem found is added to `problems`."""
    runs = defaultdict(list)
    files = sorted(glob.glob(os.path.join(folder, "*.json")))
    if not files:
        problems.append(f"no result files in {folder}/")
        return runs
    for f in files:
        d = json.load(open(f))
        missing = [k for k in REQUIRED_KEYS if k not in d]
        if missing:
            problems.append(f"{f}: missing keys {missing}")
            continue
        if d["failed"] != 0 or d["completed"] != d["num_prompts"]:
            problems.append(f"{f}: {d['completed']}/{d['num_prompts']} completed, {d['failed']} failed")
        if d["total_output_tokens"] != d["num_prompts"] * OUT_TOKENS:
            problems.append(f"{f}: {d['total_output_tokens']} output tokens, expected "
                            f"{d['num_prompts'] * OUT_TOKENS}")
        runs[int(d["max_concurrency"])].append(d)
    for c in expected_levels:
        if len(runs.get(c, [])) != REPEATS:
            problems.append(f"{folder}/: concurrency {c} has {len(runs.get(c, []))} runs, expected {REPEATS}")
    for c in runs:
        if c not in expected_levels:
            problems.append(f"{folder}/: unexpected concurrency level {c}")
    return runs


def summarize(runs):
    """Median of the repeats at each concurrency, plus min/max for error bars."""
    rows = []
    for c in sorted(runs):
        rs = runs[c]
        def med(k): return st.median(r.get(k, float("nan")) for r in rs)
        thr = [r["output_throughput"] for r in rs]
        rows.append({
            "concurrency": c, "runs": len(rs),
            "out_tok_s": st.median(thr), "out_tok_s_min": min(thr), "out_tok_s_max": max(thr),
            "tpot_p50_ms": med("median_tpot_ms"), "itl_p50_ms": med("median_itl_ms"),
            "itl_p99_ms": med("p99_itl_ms"), "ttft_p50_ms": med("median_ttft_ms"),
            "ttft_p99_ms": med("p99_ttft_ms"),
        })
    for r in rows:   # throughput x time per token = requests actually running together
        r["running_batch"] = r["out_tok_s"] * r["tpot_p50_ms"] / 1000
    return rows


def kv_tokens_from_log(path, problems):
    if not os.path.exists(path):
        problems.append(f"missing {path}")
        return None
    m = re.search(r"GPU KV cache size: ([\d,]+) tokens", open(path).read())
    if not m:
        problems.append(f"{path}: no 'GPU KV cache size' line found")
        return None
    return int(m.group(1).replace(",", ""))


def load_predictions(path, problems):
    if not os.path.exists(path):
        problems.append(f"missing {path} (run: python3 model/roofline.py)")
        return {}
    with open(path) as f:
        pred = {int(float(r["concurrency"])): {k: float(v) for k, v in r.items()} for r in csv.DictReader(f)}
    absent = [c for c in LEVELS if c not in pred]
    if absent:
        problems.append(f"{path}: no prediction for concurrency {absent}")
    return pred


def load_telemetry(path, problems):
    series = defaultdict(list)          # metric name -> [(t, value)]
    want = {"vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc",
            "vllm:num_requests_running", "vllm:num_requests_waiting"}
    try:
        for line in open(path):
            parts = line.split()
            if len(parts) < 3:
                continue
            name = parts[1].split("{")[0]
            if name in want:
                series[name].append((int(parts[0]), float(parts[-1])))
    except OSError:
        problems.append(f"missing {path}")
        return series
    if not (series.get("vllm:kv_cache_usage_perc") or series.get("vllm:gpu_cache_usage_perc")):
        problems.append(f"{path}: no KV cache usage samples (check the pattern in telemetry.sh)")
    for name in ["vllm:num_requests_running", "vllm:num_requests_waiting"]:
        if not series.get(name):
            problems.append(f"{path}: no {name} samples")
    return series


def style_x(ax, levels):
    ax.set_xscale("log", base=2)
    ax.set_xticks(levels)
    ax.set_xticklabels([str(c) for c in levels])
    ax.set_xlabel("Concurrent requests")


def knee_band(ax, kv_tokens, label=True):
    lo, hi = kv_tokens / TOKENS_FULL, kv_tokens / TOKENS_AVG
    ax.axvspan(lo, hi, color=BAND, zorder=0)
    if label:
        ax.text(hi * 1.04, 0.03, "KV cache full", transform=ax.get_xaxis_transform(),
                ha="left", va="bottom", color=INK2, fontsize=9)


def end_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points",
                va="center", color=INK, fontsize=9)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"  wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--skip-080", action="store_true",
                    help="analyze only the main 0.90 sweep; ignore the 0.80 memory runs")
    a = ap.parse_args()

    # Load and check everything first; stop with the full list of problems if any.
    problems = []
    runs = load_runs(os.path.join(a.results, "exp1"), LEVELS, problems)
    kv = kv_tokens_from_log(os.path.join(a.results, "server_util0.90.log"), problems)
    if a.skip_080:
        low_runs, kv_low = {}, None
    else:
        low_runs = load_runs(os.path.join(a.results, "exp1_util080"), LEVELS_080, problems)
        kv_low = kv_tokens_from_log(os.path.join(a.results, "server_util0.80.log"), problems)
    pred = load_predictions("model/predictions.csv", problems)
    tel = load_telemetry(os.path.join(a.results, "exp1", "vllm_metrics.log"), problems)
    if problems:
        print("Cannot continue. Problems found:")
        for p in problems:
            print("  -", p)
        raise SystemExit(1)

    os.makedirs(a.out, exist_ok=True)
    rows = summarize(runs)
    levels = [r["concurrency"] for r in rows]
    low = summarize(low_runs) if low_runs else []

    # ---- summary table + CSV -------------------------------------------------------
    for r in rows:
        p = pred.get(r["concurrency"])
        r["pred_tok_s"] = p["tok_per_s"] if p else float("nan")
        r["pred_tpot_ms"] = p["tpot_ms"] if p else float("nan")
        r["tpot_vs_floor_pct"] = 100 * r["pred_tpot_ms"] / r["tpot_p50_ms"]
    print(f"\nKV cache: {kv:,} tokens -> knee between {kv / TOKENS_FULL:.0f} and "
          f"{kv / TOKENS_AVG:.0f} requests\n")
    print(f"{'conc':>5} {'tok/s':>7} {'pred':>6} {'TPOT':>6} {'floor':>6} {'%':>4} "
          f"{'running':>8} {'ITL p99':>8} {'TTFT p50':>9}")
    for r in rows:
        print(f"{r['concurrency']:>5} {r['out_tok_s']:>7.1f} {r['pred_tok_s']:>6.0f} "
              f"{r['tpot_p50_ms']:>6.1f} {r['pred_tpot_ms']:>6.1f} {r['tpot_vs_floor_pct']:>3.0f}% "
              f"{r['running_batch']:>8.1f} {r['itl_p99_ms']:>8.1f} {r['ttft_p50_ms']:>9.0f}")
    with open(os.path.join(a.results, "exp1_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f"\n  wrote {os.path.join(a.results, 'exp1_summary.csv')}")

    # ---- 1. throughput ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.2))
    knee_band(ax, kv)
    y = [r["out_tok_s"] for r in rows]
    err = [[r["out_tok_s"] - r["out_tok_s_min"] for r in rows],
           [r["out_tok_s_max"] - r["out_tok_s"] for r in rows]]
    ax.errorbar(levels, y, yerr=err, color=BLUE, marker="o", markersize=5, capsize=3)
    end_label(ax, levels[-1], y[-1], "Measured", BLUE)
    if pred:
        py = [pred[c]["tok_per_s"] for c in levels if c in pred]
        ax.plot([c for c in levels if c in pred], py, color=INK2, linestyle="--", linewidth=1.5)
        end_label(ax, levels[-1], py[-1], "Roofline bound", INK2)
    if low:
        ly = [r["out_tok_s"] for r in low]
        ax.plot([r["concurrency"] for r in low], ly, color=ORANGE, marker="s", markersize=5)
        end_label(ax, low[-1]["concurrency"], ly[-1], "Memory 0.80", ORANGE)
    style_x(ax, levels)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Output tokens per second")
    ax.set_title("Throughput stops scaling when the KV cache fills", loc="left", color=INK, fontsize=11)
    save(fig, os.path.join(a.out, "exp1_throughput.png"))

    # ---- 2. time per output token ------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.2))
    knee_band(ax, kv)
    ty = [r["tpot_p50_ms"] for r in rows]
    ax.plot(levels, ty, color=BLUE, marker="o", markersize=5)
    end_label(ax, levels[-1], ty[-1], "Measured", BLUE)
    if pred:
        py = [pred[c]["tpot_ms"] for c in levels if c in pred]
        ax.plot([c for c in levels if c in pred], py, color=INK2, linestyle="--", linewidth=1.5)
        end_label(ax, levels[-1], py[-1], "Bandwidth floor", INK2)
    style_x(ax, levels)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Time per output token, median (ms)")
    ax.set_title("Each token gets slower than the decode-only model predicts", loc="left", color=INK, fontsize=11)
    save(fig, os.path.join(a.out, "exp1_tpot.png"))

    # ---- 3. requests actually running ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.2))
    lo, hi = kv / TOKENS_FULL, kv / TOKENS_AVG
    ax.axhspan(lo, hi, color=BAND, zorder=0)
    ax.text(levels[0], (lo + hi) / 2, f"  KV limit {lo:.0f}-{hi:.0f}", va="center", color=INK2, fontsize=9)
    ax.plot(levels, levels, color=AXIS, linestyle=":", linewidth=1.5)
    end_label(ax, levels[-1], levels[-1], "All requests running", INK2)
    by = [r["running_batch"] for r in rows]
    ax.plot(levels, by, color=BLUE, marker="o", markersize=5)
    end_label(ax, levels[-1], by[-1], "Measured", BLUE)
    if low:
        lb = [r["running_batch"] for r in low]
        ax.plot([r["concurrency"] for r in low], lb, color=ORANGE, marker="s", markersize=5)
        end_label(ax, low[-1]["concurrency"], lb[-1], "Memory 0.80", ORANGE)
        if kv_low:
            l_lo, l_hi = kv_low / TOKENS_FULL, kv_low / TOKENS_AVG
            ax.axhspan(l_lo, l_hi, color=BAND, zorder=0)
            ax.text(levels[0], (l_lo + l_hi) / 2, f"  KV limit at 0.80: {l_lo:.0f}-{l_hi:.0f}",
                    va="center", color=INK2, fontsize=9)
    style_x(ax, levels)
    ax.set_yscale("log", base=2)
    ax.set_yticks(levels)
    ax.set_yticklabels([str(c) for c in levels])
    ax.set_ylabel("Requests running together\n(throughput x time per token)")
    ax.set_title("The running batch caps where the KV cache predicts", loc="left", color=INK, fontsize=11)
    save(fig, os.path.join(a.out, "exp1_running_batch.png"))

    # ---- 4. time to first token ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.2))
    knee_band(ax, kv)
    m50 = [r["ttft_p50_ms"] / 1000 for r in rows]
    m99 = [r["ttft_p99_ms"] / 1000 for r in rows]
    ax.plot(levels, m50, color=BLUE, marker="o", markersize=5)
    end_label(ax, levels[-1], m50[-1], "Median", BLUE)
    ax.plot(levels, m99, color=AQUA, marker="^", markersize=5)
    end_label(ax, levels[-1], m99[-1], "p99", AQUA)
    style_x(ax, levels)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel("Time to first token (s, log scale)")
    ax.set_title("Past the knee, new requests wait in a queue", loc="left", color=INK, fontsize=11)
    save(fig, os.path.join(a.out, "exp1_ttft.png"))

    # ---- 5. telemetry timeline ---------------------------------------------------------------
    usage = tel.get("vllm:kv_cache_usage_perc") or tel.get("vllm:gpu_cache_usage_perc")
    t0 = usage[0][0]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True)
    a1.plot([(t - t0) / 60 for t, _ in usage], [100 * v for _, v in usage], color=BLUE, linewidth=1)
    a1.set_ylim(0, 105)
    a1.set_ylabel("KV cache used (%)")
    a1.set_title("Over the whole sweep: the cache fills, then requests queue", loc="left", color=INK, fontsize=11)
    for name, color, label in [("vllm:num_requests_running", BLUE, "Running"),
                               ("vllm:num_requests_waiting", ORANGE, "Waiting")]:
        pts = tel.get(name, [])
        if pts:
            a2.plot([(t - t0) / 60 for t, _ in pts], [v for _, v in pts], color=color, linewidth=1, label=label)
    a2.set_ylabel("Requests")
    a2.set_xlabel("Minutes since the sweep started")
    a2.legend(loc="upper left")
    save(fig, os.path.join(a.out, "exp1_telemetry.png"))


if __name__ == "__main__":
    main()
