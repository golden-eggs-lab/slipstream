#!/usr/bin/env python3
"""Experiment 5 (cardinality of the streamed records): how many records does Slipstream's
streaming injection deliver per query, empirically?
Experiment 1 logs, IVF, NQ-open / TriviaQA / HotpotQA / ASQA / MTRAG, all four LLMs x three warm
runs (no re-run).

Per query (`d_doc_ids` = D, `dp_doc_ids` / `sp_chunk_log` = what streaming delivered):
  injections  number of injected batches
  delivered   distinct records delivered beyond D (= |D'|)
  effective   records from batches that landed before the answer finished (the rest arrive
              too late to influence it; landing time = batch rel_t0_ms vs TTFT + decode time)
`delivered` is a property of the scan (each checkpoint adds the newly surfaced top-(K+K') records,
at most min(i, K') at the i-th batch, until the high budget), so it is identical across LLMs and
runs; `effective` depends on execution speed and is reported as mean +- std over the 12 runs.

Writes results/inject_count/table_inject_count.tex.
"""
import json
import os
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

DIRS = ["results/exp1_main_e2e", "results/exp1_main_e2e_run2", "results/exp1_main_e2e_run3"]
LLMS = ["llama-8b", "qwen-32b", "llama-70b", "qwen-72b"]
BENCHES = [("nq_open", "NQ-open"), ("triviaqa", "TriviaQA"), ("hotpot_stream", "HotpotQA"),
           ("asqa", "ASQA"), ("mtrag", "MTRAG")]
KP = {"nq_open": 2, "triviaqa": 2, "hotpot_stream": 2, "asqa": 2, "mtrag": 4}   # top_k_dp in benchmarks.yaml (Exp1)
OUT = Path("results/inject_count")


def per_run(path):
    rows = [r for r in (json.loads(l) for l in open(path) if l.strip())
            if not r.get("is_warmup") and not r.get("error")]
    out = []
    for r in rows:
        d = set(r.get("d_doc_ids") or [])
        end = r["sp_ttft_ms"] + r["sp_decode_ms"] if r.get("sp_decode_ms") else None
        seen, eff = set(d), 0
        for c in (r.get("sp_chunk_log") or []):
            new = [x for x in c.get("doc_ids") or [] if x not in seen]
            seen.update(new)
            if end is None or c["rel_t0_ms"] <= end:
                eff += len(new)
        out.append({"idx": r["idx"], "K": len(d), "inj": len(r.get("sp_chunk_log") or []),
                    "deliv": len([x for x in dict.fromkeys(r.get("dp_doc_ids") or []) if x not in d]),
                    "eff": eff, "dp": tuple(r.get("dp_doc_ids") or [])})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines, summary = [], {}
    print(f"{'Benchmark':9s} {'K':>2s} {'K_prime':>7s} {'K+K_prime':>9s} | {'inj/q':>5s} {'delivered/q':>11s} "
          f"{'med':>3s} {'p90':>3s} {'max':>3s} {'x K_prime':>9s} | {'effective/q (12 runs)':>21s} | identical D'")
    for bench, name in BENCHES:
        runs = [per_run(f"{d}/{bench}__ours__{llm}__warm.jsonl") for llm in LLMS for d in DIRS]
        ref = runs[0]
        same = all({q["idx"]: q["dp"] for q in R} == {q["idx"]: q["dp"] for q in ref} for R in runs)
        K = st.mode(q["K"] for q in ref)
        deliv = sorted(q["deliv"] for q in ref)
        inj = st.mean(q["inj"] for q in ref)
        eff = [st.mean(q["eff"] for q in R) for R in runs]
        m_del = st.mean(deliv)
        p90 = deliv[int(0.9 * len(deliv))]
        print(f"{name:9s} {K:2d} {KP[bench]:7d} {K + KP[bench]:9d} | {inj:5.2f} {m_del:11.2f} "
              f"{st.median(deliv):3.0f} {p90:3d} {deliv[-1]:3d} {m_del / KP[bench]:8.2f}x | "
              f"{st.mean(eff):12.2f} ± {st.pstdev(eff):.2f}  | {same} (n={len(ref)})")
        summary[bench] = {"K": K, "K_prime": KP[bench], "injections": inj, "delivered_mean": m_del,
                          "delivered_median": st.median(deliv), "delivered_p90": p90,
                          "delivered_max": deliv[-1], "effective_mean": st.mean(eff),
                          "effective_std": st.pstdev(eff), "identical_across_runs": same, "n": len(ref)}
        lines.append(f"{name} & {K} & {KP[bench]} & {inj:.2f} & {m_del:.2f} & "
                     f"{st.median(deliv):.0f} / {p90} / {deliv[-1]} & "
                     f"{st.mean(eff):.2f}\\,{{\\tiny$\\pm${st.pstdev(eff):.2f}}} \\\\")
    json.dump(summary, open(OUT / "inject_count.json", "w"), indent=1)

    tabular = ("\\begin{tabular}{@{}l cc ccc c@{}}\n\\toprule\n"
               " & & & \\multicolumn{3}{c}{Delivered by streaming} & Landed before \\\\\n"
               "\\cmidrule(lr){4-6}\n"
               "Benchmark & $K$ & $K'$ & Injections & Records & Median / P90 / Max & answer end \\\\\n"
               "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}")
    note = ("Per query, IVF, Experiment~1 (4 LLMs $\\times$ 3 runs). Records = distinct records "
            "injected beyond the $K$ prompt-time records; full-context prefills $K+K'$. Delivered "
            "records are identical across LLMs and runs; the last column (mean $\\pm$ std over the "
            "12 runs) counts only records whose batch arrived before the answer finished.")
    (OUT / "table_inject_count.tex").write_text(
        "% Injected-record counts (generated by experiments/studies/replay/build_inject_count_latex.py).\n"
        "\\begin{table}[h]\n\\centering\\small\n"
        "\\caption{Records \\system\\ injects per query through streaming injection.}\n"
        "\\label{tab:inject-count}\n" + tabular + "\n\n\\vspace{2pt}\n\\footnotesize\n"
        + note + "\n\\end{table}\n")
    print(f"\nwrote {OUT}/table_inject_count.tex")



if __name__ == "__main__":
    main()
