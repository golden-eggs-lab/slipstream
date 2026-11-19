#!/usr/bin/env python3
"""Timing ablation: answer quality when every Slipstream injection lands D generated tokens later
than it natively does (native order, deterministic replay harness, qwen-32b).

  D = 0         -> native replay (origA)
  D = 8..256    -> <bench>__delay<D>__qwen-32b.jsonl
  references    -> Experiment 1 small-context (never injected) and full-context (all records
                   prefilled), both deterministic, from results/exp1_main_e2e

For each delay it reports the quality, the share of injected chunks that only arrived after the
answer had finished (too late to matter), the delay in ms (D x the bench's median per-token decode
time), and the share of Slipstream's native gain over small-context that survives the delay.
Metric per benchmark = Figure 1's: NQ / TriviaQA EM, HotpotQA substring EM, ASQA Disambig,
MTRAG tok-F1.
"""
import json
import os
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_order_ablation_ext import BENCHES, quality

DIR = "results/order_ablation"
DELAYS = [0, 8, 16, 32, 64, 128, 256]


def load_rows(path):
    if not os.path.exists(path):
        return None
    return {r["idx"]: r for r in (json.loads(l) for l in open(path) if l.strip())
            if not r.get("error") and not r.get("is_warmup")}


def main():
    for bench, name, metric in BENCHES:
        arms = {d: load_rows(f"{DIR}/{bench}__{'origA' if d == 0 else f'delay{d}'}__qwen-32b.jsonl")
                for d in DELAYS}
        small = load_rows(f"results/exp1_main_e2e/{bench}__baseline__qwen-32b__warm.jsonl")
        full = load_rows(f"results/exp1_main_e2e/{bench}__static_seq__qwen-32b__warm.jsonl")
        if not arms[0]:
            print(f"\n### {name}: native pending")
            continue
        # an arm still being written covers only part of native's questions; leave it out
        have = {d: R for d, R in arms.items() if R and set(arms[0]) <= set(R)}
        keys = set.intersection(*(set(R) for R in have.values()), set(small), set(full))
        keys = [k for k in keys if all(quality(bench, R[k]) is not None for R in have.values())
                and quality(bench, small[k]) is not None and quality(bench, full[k]) is not None]

        def q(R):
            return 100 * st.mean(quality(bench, R[k]) for k in keys)
        nat = have[0]
        ms_per_tok = st.median(r["sp_decode_ms"] / r["sp_num_generated"]
                               for r in nat.values() if r.get("sp_num_generated"))
        q_small, q_full, q_nat = q(small), q(full), q(nat)
        print(f"\n### {name} ({metric}, n={len(keys)})   small-context {q_small:.2f}   full-context {q_full:.2f}"
              f"   [~{ms_per_tok:.1f} ms/token]")
        print(f"  {'delay':>14s} {metric:>9s} {'late chunks':>12s} {'native gain kept':>17s}")
        for d in DELAYS:
            R = have.get(d)
            if not R:
                print(f"  {d:4d} tok        pending")
                continue
            late = sum(R[k].get("landed_after_decode", 0) for k in keys)
            tot = sum(len(R[k].get("gates") or []) for k in keys)
            kept = (q(R) - q_small) / (q_nat - q_small) if q_nat != q_small else float("nan")
            print(f"  {d:4d} tok ~{d * ms_per_tok / 1000:4.2f}s {q(R):9.2f} {100 * late / max(tot, 1):11.1f}% "
                  f"{100 * kept:16.0f}%")


if __name__ == "__main__":
    main()
