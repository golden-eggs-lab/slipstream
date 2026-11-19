#!/usr/bin/env python3
"""Experiment 12 (delivery order, H1): answer quality under native / oracle / random delivery
order on every Experiment 1 benchmark (qwen-32b, deterministic replay harness).

  native = origA, oracle = sorted (one-shot b_high score order),
  random = random_s{0,1,2} (three permutations; mean ± std over seeds)
Metric per benchmark = the one Figure 1 uses: NQ / TriviaQA EM, HotpotQA substring EM
(em_against_any), ASQA Disambig, MTRAG tok-F1. Differences are paired per question; the
replay's run-to-run noise is zero, so the SE below is question-sampling uncertainty only.
"""
import json
import math
import os
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_short_qa_common import em_against_any

DIR = "results/order_ablation"
BENCHES = [("nq_open", "NQ-open", "EM"), ("triviaqa", "TriviaQA", "EM"),
           ("hotpot_stream", "HotpotQA", "EM"), ("asqa", "ASQA", "Disambig"),
           ("mtrag", "MTRAG", "tok-F1")]


def quality(bench, r):
    if bench == "hotpot_stream":
        return em_against_any(r["answer"], [r["gold_answer"]])
    if bench == "asqa":
        return r.get("disambig")
    if bench == "mtrag":
        return r.get("tok_f1")
    return r.get("em")


def load(bench, tag):
    p = f"{DIR}/{bench}__{tag}__qwen-32b.jsonl"
    if not os.path.exists(p):
        return None
    out = {}
    for line in open(p):
        if line.strip():
            r = json.loads(line)
            if not r.get("error") and quality(bench, r) is not None:
                out[r["idx"]] = quality(bench, r)
    return out


SEEDS = (0, 1, 2)


def main():
    """native / oracle are single deterministic runs; random is reported as mean ± std over the
    three seeds (each seed is a different permutation), and its paired difference to native is
    taken per question on the seed-averaged random score."""
    print(f"{'Benchmark':10s} {'metric':9s} {'n':>4s} | {'native':>7s} {'oracle':>7s} {'random (3 seeds)':>16s} | "
          f"{'oracle−native':>18s} {'random−native':>18s}")
    for bench, name, metric in BENCHES:
        nat, ora = load(bench, "origA"), load(bench, "sorted")
        if not nat:
            print(f"{name:10s} {metric:9s}    (native pending)")
            continue
        # an arm still being written covers only part of native's questions; leave it out
        ora = ora if ora and set(nat) <= set(ora) else None
        rnd = [r for r in (load(bench, f"random_s{s}") for s in SEEDS) if r and set(nat) <= set(r)]
        sets = [set(nat)] + ([set(ora)] if ora else []) + [set(r) for r in rnd]
        keys = sorted(set.intersection(*sets), key=str)
        m_nat = 100 * st.mean(nat[k] for k in keys)
        m_ora = f"{100 * st.mean(ora[k] for k in keys):7.2f}" if ora else "   pend"
        if rnd:
            per_seed = [100 * st.mean(r[k] for k in keys) for r in rnd]
            sd = st.pstdev(per_seed) if len(per_seed) > 1 else 0.0
            m_rnd = f"{st.mean(per_seed):7.2f}±{sd:.2f} ({len(rnd)}s)"
            rnd_avg = {k: st.mean(r[k] for r in rnd) for k in keys}
        else:
            m_rnd, rnd_avg = "pend", None

        def diff(other):
            if not other:
                return "pending".rjust(18)
            d = [other[k] - nat[k] for k in keys]
            m, se = 100 * st.mean(d), 100 * st.stdev(d) / math.sqrt(len(d))
            return f"{m:+6.2f}±{se:.2f} (z={m / se if se else 0:+.1f})"
        print(f"{name:10s} {metric:9s} {len(keys):4d} | {m_nat:7.2f} {m_ora} {m_rnd:>16s} | "
              f"{diff(ora)} {diff(rnd_avg)}")


if __name__ == "__main__":
    main()
