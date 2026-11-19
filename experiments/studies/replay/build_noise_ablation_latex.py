#!/usr/bin/env python3
"""Experiment 4 (effect of precision on answer quality): answer quality when every injected batch keeps only its gold documents
(--arm clean of eval_order_ablation.py) vs. the native replay (origA), qwen-32b.

Cells: Experiment 1 on IVF (NQ-open, TriviaQA, HotpotQA, ASQA, MTRAG) plus the Figure 6 grid
(NQ-open / ASQA / MTRAG on HNSW / Annoy / LSH). Gold = the paper's recall definition
(see eval_order_ablation.gold_docs). Both arms are deterministic, so the paired difference's SE
is question-sampling uncertainty only.

--gold oneshot: the same comparison with gold = the one-shot b_high top-(K+K') set full-context
retrieves (arm tag clean_oneshot), so "noise" is what streaming delivered beyond that set.

Always prints the table (pending cells marked). When every cell is complete it also writes
results/order_ablation/table_noise[_oneshot].tex. The paper reports the --gold oneshot variant.
"""
import argparse
import json
import math
import os
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_order_ablation_ext import quality

DIR = "results/order_ablation"
NAME = {"nq_open": "NQ-open", "triviaqa": "TriviaQA", "hotpot_stream": "HotpotQA",
        "asqa": "ASQA", "mtrag": "MTRAG"}
METRIC = {"nq_open": "EM", "triviaqa": "EM", "hotpot_stream": "EM", "asqa": "Disambig-EM",
          "mtrag": "tok-F1"}
INDEX = {"ivf": "IVF", "hnsw": "HNSW", "annoy": "Annoy", "lsh": "LSH"}
GRID = [(b, i) for b in ("nq_open", "asqa", "mtrag") for i in ("ivf", "hnsw", "annoy", "lsh")]
ORDER = GRID + [(b, "ivf") for b in ("triviaqa", "hotpot_stream")]   # Figure 6 grid first


def load(bench, index, tag):
    stem = bench if index == "ivf" else f"{bench}_{index}"
    p = f"{DIR}/{stem}__{tag}__qwen-32b.jsonl"
    if not os.path.exists(p):
        return None
    return {r["idx"]: r for r in (json.loads(l) for l in open(p) if l.strip())
            if not r.get("error") and quality(bench, r) is not None}


def src_rows(bench, index):
    import eval_order_ablation as E
    return E.load_rows(bench, index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="benchmark", choices=["benchmark", "oneshot"])
    oneshot = ap.parse_args().gold == "oneshot"
    tag, suf = ("clean_oneshot", "_oneshot") if oneshot else ("clean", "")
    rows, complete = [], True
    print(f"{'Benchmark':9s} {'Index':5s} {'n':>4s} | {'native':>7s} {'clean':>7s} | {'clean-native':>20s} | "
          f"{'injected/q native -> clean':>27s}")
    for bench, index in ORDER:
        nat, cl = load(bench, index, "origA"), load(bench, index, tag)
        need = len(src_rows(bench, index))
        if not nat or not cl or len(nat) < need or len(cl) < need:
            complete = False
            have = f"native {len(nat) if nat else 0}/{need}, clean {len(cl) if cl else 0}/{need}"
            print(f"{NAME[bench]:9s} {INDEX[index]:5s}      pending ({have})")
            continue
        keys = sorted(set(nat) & set(cl), key=str)
        qn = 100 * st.mean(quality(bench, nat[k]) for k in keys)
        qc = 100 * st.mean(quality(bench, cl[k]) for k in keys)
        d = [quality(bench, cl[k]) - quality(bench, nat[k]) for k in keys]
        m, se = 100 * st.mean(d), 100 * st.stdev(d) / math.sqrt(len(d))
        z = m / se if se else 0.0
        inj_n = st.mean(len(nat[k]["injected_order"]) for k in keys)
        inj_c = st.mean(len(cl[k]["injected_order"]) for k in keys)
        print(f"{NAME[bench]:9s} {INDEX[index]:5s} {len(keys):4d} | {qn:7.2f} {qc:7.2f} | "
              f"{m:+6.2f}±{se:.2f} (z={z:+.1f}) | {inj_n:12.2f} -> {inj_c:.2f}")
        rows.append((bench, index, qn, qc, m, z, inj_n, inj_c))
    if not complete:
        print("\n(incomplete: LaTeX not written)")
        return

    # paper style (table/abl_woattn.tex): mean\,{\tiny$\pm$std}; both arms are single deterministic
    # replays, so the std is 0.00. Delta and the record counts are shown plain, as in the paper.
    pm = lambda v: f"{v:.2f}\\,{{\\tiny$\\pm$0.00}}"
    lines, prev = [], None
    for bench, index, qn, qc, m, z, inj_n, inj_c in rows:
        if prev is not None and bench != prev:
            lines.append("\\midrule")
        first = bench != prev
        lines.append(f"{NAME[bench] if first else ''} & {METRIC[bench] if first else ''} & {INDEX[index]} & "
                     f"{pm(qn)} & {pm(qc)} & {m:+.2f} & "
                     f"{inj_n:.2f} & {inj_c:.2f} \\\\")
        prev = bench
    tabular = ("\\begin{tabular}{@{}lll ccc cc@{}}\n\\toprule\n"
               " & & & \\multicolumn{3}{c}{Answer quality (\\%)} & \\multicolumn{2}{c}{Injected records / query} \\\\\n"
               "\\cmidrule(lr){4-6}\\cmidrule(l){7-8}\n"
               "Benchmark & Metric & Index & Native & Noise removed & $\\Delta$ & Native & Noise removed \\\\\n"
               "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}")
    note = (("Noise removed: every injected batch keeps only the records in the one-shot "
             "$b_{\\text{high}}$ top-$(K+K')$ set that full-context retrieves; a batch left empty is "
             "not injected.") if oneshot else
            ("Noise removed: every injected batch keeps only its gold records (answer-bearing for "
             "NQ-open and TriviaQA, annotated gold passages otherwise); a batch left empty is not "
             "injected."))
    out = Path(f"{DIR}/table_noise{suf}.tex")
    out.write_text(
        "% Noise ablation (generated by experiments/studies/replay/build_noise_ablation_latex.py).\n"
        "\\begin{table}[h]\n\\centering\\small\n"
        "\\caption{Answer quality of \\system\\ when the "
        + ("records outside the one-shot top-$(K+K')$ set" if oneshot else "non-gold records")
        + " are removed from every "
        "injected batch (qwen-32b, replay of the logged runs; IVF is Experiment~1, HNSW/Annoy/LSH "
        "the cross-index runs of Figure~6).}\n"
        f"\\label{{tab:noise{suf.replace('_', '-')}}}\n" + tabular + "\n\n\\vspace{2pt}\n\\footnotesize\n" + note
        + "\n\\end{table}\n")
    print(f"\nwrote {out}")



if __name__ == "__main__":
    main()
