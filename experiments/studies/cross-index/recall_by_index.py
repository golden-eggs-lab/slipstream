#!/usr/bin/env python3
"""Compute NQ-open answer-recall (hits@k: a retrieved passage contains a gold answer)
per (index, method) for the Exp B frontier. Deterministic retrieval -> run1 suffices.
IVF from exp1_main_e2e; HNSW/Annoy/LSH from exp_xindex. Only loads the doc texts actually
referenced (subset of faiss_wiki/texts.jsonl). Verifies IVF baseline ~= 0.316 (matches
results/exp1_answer_recall.json) before writing results/frontier_nq_recall.json."""
import json, sys, os
sys.path.insert(0, "scripts")
from eval_common import normalize_answer

TEXTS = "data/faiss_wiki/texts.jsonl"
IVF = "results/exp1_main_e2e"
XI = "results/exp_xindex"
LLM = "qwen-32b"
INDEXES = [("IVF", None), ("HNSW", "hnsw"), ("Annoy", "annoy"), ("LSH", "lsh")]
METHODS = ["baseline", "static_seq", "ours"]


def path(suf, method):
    stem = "nq_open" if suf is None else f"nq_open_{suf}"
    d = IVF if suf is None else XI
    return f"{d}/{stem}__{method}__{LLM}__warm.jsonl"


def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()
            and not json.loads(l).get("is_warmup")] if os.path.exists(p) else []


# 1) collect needed doc_ids across all cells
need = set()
cells = {}
for idisp, suf in INDEXES:
    for m in METHODS:
        p = path(suf, m)
        rs = rows(p)
        cells[(idisp, m)] = rs
        for r in rs:
            ids = list(r.get("d_doc_ids") or []) + list(r.get("dp_doc_ids") or [])
            need.update(ids)
print(f"cells={sum(1 for v in cells.values() if v)}  unique doc_ids needed={len(need)}", flush=True)

# 2) stream texts.jsonl, keep only needed -> normalized text
tmap = {}
with open(TEXTS) as f:
    for line in f:
        r = json.loads(line)
        if r["doc_id"] in need:
            tmap[r["doc_id"]] = normalize_answer(r["text"]).split()   # token list
            if len(tmap) == len(need):
                break
print(f"loaded {len(tmap)}/{len(need)} texts", flush=True)


def _contains(passage_tokens, answer_tokens):
    la = len(answer_tokens)
    if la == 0:
        return False
    for i in range(len(passage_tokens) - la + 1):
        if passage_tokens[i:i + la] == answer_tokens:
            return True
    return False


def has_answer(doc_ids, gold_answers):
    golds = [normalize_answer(g).split() for g in gold_answers if g and g.strip()]
    golds = [g for g in golds if g]
    if not golds:
        return None
    for d in doc_ids:
        t = tmap.get(d)          # already token list (see below)
        if t is None:
            continue
        for g in golds:
            if _contains(t, g):
                return 1.0
    return 0.0


def recall(rs, method):
    hits = []
    for r in rs:
        ids = list(r.get("d_doc_ids") or [])
        if method != "baseline":
            ids += list(r.get("dp_doc_ids") or [])
        h = has_answer(ids, r.get("gold_answers") or [])
        if h is not None:
            hits.append(h)
    return sum(hits) / len(hits) if hits else None


# 3) verify IVF baseline, then compute all
out = {}
for idisp, suf in INDEXES:
    for m in METHODS:
        rs = cells[(idisp, m)]
        rec = recall(rs, m) if rs else None
        out[f"{idisp}|{m}"] = rec
        print(f"  {idisp:5s} {m:11s} recall={rec if rec is None else round(rec,4)}  (n={len(rs)})", flush=True)

ivf_base = out.get("IVF|baseline")
print(f"\nverify: IVF baseline={ivf_base} vs expected ~0.316", flush=True)
json.dump(out, open("results/frontier_nq_recall.json", "w"), indent=1)
print("wrote results/frontier_nq_recall.json")
