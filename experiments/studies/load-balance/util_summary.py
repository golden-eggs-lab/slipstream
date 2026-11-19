#!/usr/bin/env python3
"""Experiment 17 (CPU-GPU utilization): summarize the Δb sweep of run_util_sweep.sh.

Per request (fields recorded by slipstream/util_sampler.py over the generation window, from the
start of prefill to the last answer token):
  CPU utilization  sp_util_cpu_ms / sp_util_window_ms: the share of one core the single-threaded
                   streaming search keeps busy (its steps run one after another, never at once)
  GPU utilization  sp_util_gpu: NVML hardware utilization averaged over the window's samples
                   (one about every 200 ms)
Per run, both are averaged over the requests and their ratio is CPU / GPU; the printed values are
mean +- std over the 3 runs, next to TTFT and answer quality.

Reads results/util_sweep{,_run2,_run3}/<bench>/chunk_<Δb>.jsonl; writes
results/util_sweep_summary.json.
"""
import json
import os
import statistics as st

RUNS = ["util_sweep", "util_sweep_run2", "util_sweep_run3"]
BENCH = {"nq": ("NQ-open", "em"), "asqa": ("ASQA", "disambig"), "mtrag": ("MTRAG", "tok_f1")}
CHUNK = [1, 2, 4, 8]
KEYS = ["ttft", "q", "cpu", "gpu", "ratio"]


def rows(path):
    if not os.path.exists(path):
        return []
    return [r for r in (json.loads(l) for l in open(path) if l.strip())
            if not r.get("is_warmup") and not r.get("error") and not r.get("skipped")]


def summarize(rs, qcol):
    rs = [r for r in rs if r.get("sp_util_window_ms")]
    cpu = st.mean(100 * r["sp_util_cpu_ms"] / r["sp_util_window_ms"] for r in rs)
    gpu = st.mean(r["sp_util_gpu"] for r in rs if r.get("sp_util_gpu") is not None)
    return {"ttft": st.mean(r["sp_user_ttft_ms"] for r in rs),
            "q": 100 * st.mean(r[qcol] for r in rs if r.get(qcol) is not None),
            "cpu": cpu, "gpu": gpu, "ratio": cpu / gpu, "n": len(rs)}


def main():
    out = {}
    for b, (name, qcol) in BENCH.items():
        print(f"\n### {name}  (Slipstream; utilization over the generation window)")
        print(f"  {'Δb':>3s} | {'TTFT ms':>12s} {'quality':>12s} | {'CPU util %':>11s} {'GPU util %':>11s} "
              f"{'CPU/GPU':>12s} | n per run")
        pts = {}
        for c in CHUNK:
            per_run = [summarize(rows(f"results/{R}/{b}/chunk_{c}.jsonl"), qcol) for R in RUNS]
            p = {k: (st.mean(x[k] for x in per_run), st.pstdev(x[k] for x in per_run)) for k in KEYS}
            p["n"] = [x["n"] for x in per_run]
            pts[str(c)] = p
            print(f"  {c:3d} | {p['ttft'][0]:6.1f}±{p['ttft'][1]:4.1f} {p['q'][0]:6.2f}±{p['q'][1]:4.2f} | "
                  f"{p['cpu'][0]:5.1f}±{p['cpu'][1]:4.1f} {p['gpu'][0]:5.1f}±{p['gpu'][1]:4.1f} "
                  f"{p['ratio'][0]:5.3f}±{p['ratio'][1]:5.3f} | {p['n']}")
        out[b] = pts
    json.dump(out, open("results/util_sweep_summary.json", "w"), indent=1)
    print("\nwrote results/util_sweep_summary.json")


if __name__ == "__main__":
    main()
