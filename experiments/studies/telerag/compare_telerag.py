#!/usr/bin/env python3
"""TeleRAG vs Slipstream on the Experiment 1 benchmarks (NQ, TriviaQA, HotpotQA, ASQA, MTRAG), one LLM.

Slipstream cells (Small context, Full context, Slipstream) come from Experiment 1
(results/exp1_main_e2e{,_run2,_run3}, warm). TeleRAG cells come from
results/telerag_e2e_<llm>{,_run2,_run3}/<bench>__<system>.jsonl, written by
vllm_e2e/run_e2e.sh in the TeleRAG port:
  telerag_<setting>  HyDE + lookahead prefetch + GPU search, faiss on the CPU for
                     misses; settings (prefetch budget, GPU buffer) are listed in
                     run_e2e.sh: hit93 / hit87 match the paper's H100/H200 and RTX4090
                     NQ hit rates, h200 / rtx4090 use its GB values, formula moves the
                     whole index
  hyde_faiss         TeleRAG's baseline: HyDE + faiss on the CPU, no prefetch

TeleRAG answers are scored with the Experiment 1 scorers:
  NQ, TriviaQA  EM of the CoT-extracted answer (em_against_any)
  HotpotQA      substring EM against the answer (eval_common.exact_match)
  ASQA  Disambig-EM (eval_asqa.disambig)
  MTRAG token F1 against the reference answer (eval_common.token_f1)
Recall uses each benchmark's convention: answer recall (NQ, TriviaQA), gold
Wikipedia titles (HotpotQA supporting facts, ASQA), reference passages
(MTRAG); every row is recomputed with the same function.

Like Experiment 1, timing and quality are the mean of the per-run means. All rows of
a benchmark use the turns every system answered. "vs Slip" is the paired
quality difference to Slipstream (mean over runs per turn) with its z.

Usage: python experiments/studies/telerag/compare_telerag.py [--llm qwen-32b] [--benches nq_open ...] [--json out.json]
"""
import argparse
import glob
import json
import math
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # + env.sh PYTHONPATH for eval_*
from eval_common import normalize_answer, token_f1, exact_match
from eval_short_qa_common import extract_cot_answer, em_against_any
from eval_asqa import disambig, recall_ci
from eval_mtrag_stream import recall_ids

BENCHES = ["nq_open", "triviaqa", "hotpot_stream", "asqa", "mtrag"]
QNAME = {"nq_open": "EM", "triviaqa": "EM", "hotpot_stream": "EM", "asqa": "Disambig",
         "mtrag": "Tok-F1"}
ANSWER_RECALL = ("nq_open", "triviaqa")
WIKI_TEXTS = "data/faiss_wiki/texts.jsonl"
EXP1 = ["results/exp1_main_e2e", "results/exp1_main_e2e_run2", "results/exp1_main_e2e_run3"]
SLIP = [("baseline", "Small context", "base_"), ("static_seq", "Full context", "static_"),
        ("ours", "Slipstream", "sp_")]
TELE_NAMES = {"telerag_hit93": "TeleRAG hit 93% (H200)", "telerag_hit87": "TeleRAG hit 87% (4090)",
              "telerag_h200": "TeleRAG 24GB/10GB (H200)", "telerag_rtx4090": "TeleRAG 3.75GB (4090)",
              "telerag_formula": "TeleRAG formula (all GPU)", "hyde_faiss": "HyDE + CPU faiss"}


def tele_name(system):
    if system.startswith("telerag_bound"):
        return f"TeleRAG bound {system[len('telerag_bound'):]}%"
    for prefix, label in [("teleslip_noinj_bound", "TeleRAG+Slip no-inject"),
                          ("teleslip_wait_bound", "TeleRAG+Slip wait-CPU"),
                          ("teleslip_bound", "TeleRAG+Slip")]:
        if system.startswith(prefix):
            return f"{label} bound {system[len(prefix):]}%"
    return TELE_NAMES.get(system, system)
QFIELD = {"nq_open": "em", "triviaqa": "em", "hotpot_stream": "em", "asqa": "disambig",
          "mtrag": "tok_f1"}


def rows(path):
    if not os.path.exists(path):
        return {}
    out = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            if not r.get("is_warmup") and not r.get("skipped") and not r.get("error"):
                out[int(r["idx"])] = r
    return out


def has_answer(doc_ids, golds, tmap):
    golds = [normalize_answer(g).split() for g in golds if g and g.strip()]
    golds = [g for g in golds if g]
    if not golds:
        return None
    for d in doc_ids:
        t = tmap.get(d) or []
        for g in golds:
            if any(t[i:i + len(g)] == g for i in range(len(t) - len(g) + 1)):
                return 1.0
    return 0.0


def load_texts(path, need):
    tmap = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["doc_id"] in need:
                tmap[r["doc_id"]] = normalize_answer(r["text"]).split()
                if len(tmap) == len(need):
                    break
    return tmap


def score_tele(bench, r):
    if bench in ANSWER_RECALL:
        return em_against_any(extract_cot_answer(r["answer"]), r["gold_answers"])
    if bench == "hotpot_stream":
        return exact_match(r["answer"], r["gold_answer"])
    if bench == "asqa":
        return disambig(r["answer"], r["qa_pairs"])
    return token_f1(r["answer"], r["gold_answer"])


def recall(bench, doc_ids, task, tmap):
    if bench in ANSWER_RECALL:
        return has_answer(doc_ids, task["gold_answers"], tmap)
    if bench in ("hotpot_stream", "asqa"):
        return recall_ci(doc_ids, task["gold_titles"])
    return recall_ids(doc_ids, task["gold_doc_ids"])


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="qwen-32b")
    ap.add_argument("--benches", nargs="+", default=BENCHES, choices=BENCHES)
    ap.add_argument("--json")
    args = ap.parse_args()
    tele_dirs = [f"results/telerag_e2e_{args.llm}{s}" for s in ["", "_run2", "_run3"]]
    out = {}
    for bench in args.benches:
        tasks = {t["idx"]: t for t in map(json.loads, open(f"data/telerag_tasks/{bench}.jsonl"))}
        cells = {}   # name -> list of {idx: (quality, user_ttft, e2e, doc_ids, record)}
        for m, name, pfx in SLIP:
            runs = [rows(f"{d}/{bench}__{m}__{args.llm}__warm.jsonl") for d in EXP1]
            cells[name] = [{i: (float(r[QFIELD[bench]]), r[f"{pfx}user_ttft_ms"],
                                r[f"{pfx}user_ttft_ms"] + (r.get(f"{pfx}decode_ms") or 0),
                                list(r.get("d_doc_ids") or []) + list(r.get("dp_doc_ids") or []), r)
                            for i, r in rs.items() if r.get(f"{pfx}user_ttft_ms") is not None}
                           for rs in runs if rs]
        systems = sorted({os.path.basename(p)[len(bench) + 2:-len(".jsonl")]
                          for d in tele_dirs for p in glob.glob(f"{d}/{bench}__*.jsonl")})
        for sysname in [x for x in systems if x != "hyde_faiss"] + ["hyde_faiss"]:
            name = tele_name(sysname)
            runs = [rows(f"{d}/{bench}__{sysname}.jsonl") for d in tele_dirs]
            cells[name] = [{i: (score_tele(bench, r), r["user_ttft_ms"], r["e2e_ms"], r["doc_ids"], r)
                            for i, r in rs.items()} for rs in runs if rs]
        cells = {k: v for k, v in cells.items() if v}
        common = set(tasks)
        for runs in cells.values():
            for run in runs:
                common &= set(run)
        common = sorted(common)
        tmap = {}
        if bench in ANSWER_RECALL:
            need = {d for runs in cells.values() for i in common for d in runs[0][i][3]}
            tmap = load_texts(WIKI_TEXTS, need)

        print(f"\n== {bench}  ({QNAME[bench]}, {len(common)} common turns, {args.llm})")
        print(f"{'system':27s} {'runs':>4s} {'userTTFT':>9s} {'p95':>6s} {'e2e':>7s} {QNAME[bench]:>8s} "
              f"{'vs Slip':>14s} {'recall':>7s} | {'preLLM':>6s} {'retr':>5s} {'prefill':>7s} {'hit':>5s}")
        slip_q = {i: mean([run[i][0] for run in cells["Slipstream"]]) for i in common} \
            if "Slipstream" in cells else None
        out[bench] = {}
        for name, runs in cells.items():
            per_run = lambda k: mean([mean([run[i][k] for i in common]) for run in runs])
            q = {i: mean([run[i][0] for run in runs]) for i in common}
            ttfts = sorted(run[i][1] for run in runs for i in common)
            p95 = ttfts[int(0.95 * (len(ttfts) - 1))]
            rec = mean([recall(bench, runs[0][i][3], tasks[i], tmap) for i in common])
            vs = ""
            if slip_q and name != "Slipstream":
                d = [q[i] - slip_q[i] for i in common]
                se = st.stdev(d) / math.sqrt(len(d))
                vs = f"{100 * st.mean(d):+.2f} (z {st.mean(d) / se if se else 0:+.1f})"
            brk = ""
            rec0 = runs[0][common[0]][4]
            if "pre_llm_ms" in rec0:
                f = lambda key: mean([mean([run[i][4][key] for i in common]) for run in runs])
                hit = f("cluster_hit_rate") if rec0.get("cluster_hit_rate") is not None else None
                brk = (f"{f('pre_llm_ms') + f('embed_q_ms'):6.0f} {f('retrieval_ms'):5.0f} "
                       f"{f('ttft_ms'):7.0f} {'-' if hit is None else f'{hit:5.2f}'}")
            row = {"runs": len(runs), "user_ttft_ms": per_run(1), "p95_ms": p95, "e2e_ms": per_run(2),
                   "quality": 100 * per_run(0), "recall": rec, "vs_slipstream": vs}
            out[bench][name] = row
            print(f"{name:27s} {len(runs):4d} {row['user_ttft_ms']:9.1f} {p95:6.0f} {row['e2e_ms']:7.0f} "
                  f"{row['quality']:8.2f} {vs:>14s} {rec:7.3f} | {brk}")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
