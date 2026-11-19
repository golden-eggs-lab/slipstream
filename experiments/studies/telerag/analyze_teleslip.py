#!/usr/bin/env python3
"""TeleRAG + Slipstream plug-in vs TeleRAG at the same transmission bound (llama-8b).

For each benchmark and bound, pairs the plug-in's questions with TeleRAG's and
Slipstream's (Experiment 1) and reports: user TTFT and e2e (mean, p95), quality with the
Experiment 1 scorer, paired TTFT and quality differences to TeleRAG, and how the plug-in
split the K documents (K0 at the start, injected later, the decode token at
which the injection landed, CPU finish time) plus whether the final context
equals TeleRAG's top-K. Controls, when present: the same flow without injection
(teleslip_noinj) and waiting for the CPU search before answering (teleslip_wait).
--runs picks the run folders (default: all three); each system uses the runs it has.

Usage: python experiments/studies/telerag/analyze_teleslip.py [--runs 1 2 3]
"""
import argparse
import json
import math
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # + env.sh PYTHONPATH for eval_*
from compare_telerag import score_tele, QFIELD, QNAME

LLM = "llama-8b"
BENCHES = ["nq_open", "triviaqa", "hotpot_stream"]
BOUNDS = ["22.5", "15"]


def rows(path):
    if not os.path.exists(path):
        return {}
    return {int(r["idx"]): r for r in map(json.loads, open(path)) if not r.get("is_warmup")}


def suffix(run):
    return "" if run == 1 else f"_run{run}"


def pct(xs, p):
    xs = sorted(xs)
    return xs[int(p * (len(xs) - 1))]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=int, default=[1, 2, 3])
    args = ap.parse_args()
    for bench in BENCHES:
        q = QFIELD[bench]
        slip = [rows(f"results/exp1_main_e2e{suffix(r)}/{bench}__ours__{LLM}__warm.jsonl") for r in args.runs]
        print(f"\n== {bench} ({QNAME[bench]}, runs {args.runs})")
        print(f"{'system':24s} {'n':>4s} {'userTTFT':>9s} {'p95':>5s} {'e2e':>6s} {QNAME[bench]:>8s} "
              f"{'dTTFT vs TeleRAG':>17s} {'dQ vs TeleRAG':>15s} | {'K0':>4s} {'inj':>4s} {'@tok':>5s} "
              f"{'cpu done':>8s} {'same':>5s}")
        for b in BOUNDS:
            load = lambda name: [x for x in (rows(f"results/telerag_e2e_{LLM}{suffix(r)}/{bench}__{name}.jsonl")
                                              for r in args.runs) if x]
            tele, plug = load(f"telerag_bound{b}"), load(f"teleslip_bound{b}")
            noinj, wait = load(f"teleslip_noinj_bound{b}"), load(f"teleslip_wait_bound{b}")
            if not plug or not tele:
                continue
            common = set.intersection(*(set(x) for x in slip + tele + plug + noinj + wait))
            common = sorted(common)

            def cell(runs, ttft, e2e, qual):
                t = [ttft(r[i]) for r in runs for i in common]
                return (mean([mean([ttft(r[i]) for i in common]) for r in runs]), pct(t, 0.95),
                        mean([mean([e2e(r[i]) for i in common]) for r in runs]),
                        100 * mean([mean([qual(r[i]) for i in common]) for r in runs]))

            def paired(a, b, f):
                d = [mean([f(r[i]) for r in a]) - mean([f(r[i]) for r in b]) for i in common]
                se = st.stdev(d) / math.sqrt(len(d))
                return st.mean(d), (st.mean(d) / se if se else 0.0)

            tq = lambda r: score_tele(bench, r)
            if b == BOUNDS[0]:
                c = cell(slip, lambda r: r["sp_user_ttft_ms"],
                         lambda r: r["sp_user_ttft_ms"] + (r.get("sp_decode_ms") or 0), lambda r: float(r[q]))
                print(f"{'Slipstream':24s} {len(common):4d} {c[0]:9.0f} {c[1]:5.0f} {c[2]:6.0f} {c[3]:8.2f}")
            systems = [(f"TeleRAG bound {b}%", tele), (f"TeleRAG+Slip bound {b}%", plug),
                       (f"  no inject {b}%", noinj), (f"  wait CPU {b}%", wait)]
            for name, runs in [x for x in systems if x[1]]:
                c = cell(runs, lambda r: r["user_ttft_ms"], lambda r: r["e2e_ms"], tq)
                line = f"{name:24s} {len(common):4d} {c[0]:9.0f} {c[1]:5.0f} {c[2]:6.0f} {c[3]:8.2f}"
                if runs is not tele:
                    dt, zt = paired(runs, tele, lambda r: r["user_ttft_ms"])
                    dq, zq = paired(runs, tele, tq)
                    recs = [r[i] for r in runs for i in common]
                    inj = [r for r in recs if r["n_injected"]]
                    line += (f" {dt:8.0f} (z{zt:5.1f}) {100 * dq:+7.2f} (z{zq:4.1f}) | "
                             f"{mean([r['k_start'] for r in recs]):4.1f} {mean([r['n_injected'] for r in recs]):4.1f} "
                             f"{mean([r['tokens_before_inject'] for r in inj]):5.0f} "
                             f"{mean([r['cpu_done_rel_user_ms'] for r in inj]):8.0f} "
                             f"{mean([r['same_as_telerag'] for r in recs]):5.1%}")
                print(line)


if __name__ == "__main__":
    main()
