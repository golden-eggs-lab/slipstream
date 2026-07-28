#!/usr/bin/env python3
"""Analyze the gen-as-query FINAL matrix: results/exp3_final/apc{1,0}_run{1,2,3}/frontier_{ours,piperag}_{tag}.jsonl.
For each APC setting, report the ours-vs-true-PipeRAG frontier over 3 runs (mean+/-std):
  * Quality (substring EM)
  * E2E latency (genq_total_gen_ms)   -- decode-dominated; ours' inject overhead lands here
  * PREFILL latency (ours = genq_ttft_ms = its single D-prefill; piperag = genq_total_prefill_ms
    = round-0 prefill + Sum of per-round re-prefills) -- isolates the "ours avoids re-prefill"
    advantage, free of the decode/inject-overhead confound.
Prints per-point tables so we can pick the framing (metric x APC)."""
import json, os, statistics as st

ROOT = "/path/to/RAG/results/exp3_final"
RUNS = [1, 2, 3]
POINTS = [("gi48", "gi48"), ("gi64", "gi64"), ("gi80", "gi80"), ("gi96", "gi96"),
          ("gi128", "gi128"), ("gi48_dp3", "gi48 dp3"), ("gi48_dp4", "gi48 dp4")]


def load(p):
    if not os.path.exists(p):
        return None
    return [json.loads(l) for l in open(p) if l.strip() and not json.loads(l).get("is_warmup")]


def per_run(apc, method, tag, field):
    """mean of `field` over examples, per run -> list across the 3 runs."""
    vals = []
    for r in RUNS:
        rows = load(f"{ROOT}/apc{apc}_run{r}/frontier_{method}_{tag}.jsonl")
        if rows:
            xs = [row[field] for row in rows if row.get(field) is not None]
            if xs:
                vals.append(st.mean(xs))
    return vals


def ms(xs):
    if not xs:
        return None, None
    return st.mean(xs), (st.pstdev(xs) if len(xs) > 1 else 0.0)


def cell(apc, method, tag, field, scale=1.0):
    m, s = ms(per_run(apc, method, tag, field))
    return "  --  " if m is None else f"{scale*m:.3f}±{scale*s:.3f}"


PREFILL = {"ours": "genq_ttft_ms", "piperag": "genq_total_prefill_ms"}

for apc in (1, 0):
    print(f"\n{'='*96}\n  APC = {'ON' if apc else 'OFF'}   (ours vs true-PipeRAG, 3-run mean±std)\n{'='*96}")
    print(f"{'point':>10} | {'EM ours':>13} {'EM pp':>13} | {'E2E ours':>15} {'E2E pp':>15} | "
          f"{'prefill ours':>15} {'prefill pp':>15}")
    for tag, disp in POINTS:
        emo = cell(apc, "ours", tag, "em")
        emp = cell(apc, "piperag", tag, "em")
        e2o = cell(apc, "ours", tag, "genq_total_gen_ms")
        e2p = cell(apc, "piperag", tag, "genq_total_gen_ms")
        pfo = cell(apc, "ours", tag, PREFILL["ours"])
        pfp = cell(apc, "piperag", tag, PREFILL["piperag"])
        print(f"{disp:>10} | {emo:>13} {emp:>13} | {e2o:>15} {e2p:>15} | {pfo:>15} {pfp:>15}")
    # per-point piperag n_reprefills (context)
    print("  n_reprefills(pp):", {tag: round(ms(per_run(apc, "piperag", tag, "genq_n_reprefills"))[0] or 0, 1)
                                   for tag, _ in POINTS})
print("\nNote: prefill ours = single D-prefill (ttft); prefill pp = round-0 prefill + Sum re-prefills.")
print("      E2E includes decode (ours has ~11% inject overhead there). The 'ours avoids re-prefill'")
print("      story is cleanest on the PREFILL column (esp. APC-OFF, where re-prefills are not cached).")
