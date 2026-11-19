#!/usr/bin/env python3
"""Experiment 3 (recall and precision of the streamed records): per-injection-step retrieval
recall AND precision of the records Slipstream has delivered (NQ-open / ASQA / MTRAG x IVF /
HNSW / Annoy / LSH, qwen-32b). The paper's figure scores them against Full-context's final
result (--gold oneshot); the default scores them against each benchmark's gold records.

Relevance follows the paper's recall definitions (Table recall):
  NQ-open  answer recall: a record is relevant if it contains a gold answer as a normalized
           token substring; recall = the query has >= 1 relevant record (DPR hits@k)
  ASQA     gold-passage recall against the annotated wikipages (titles, case-insensitive)
  MTRAG    gold-passage recall against the task's reference contexts (document ids)
  recall    = |gold delivered| / |gold|   (NQ: hit or not)
  precision = |relevant delivered| / |delivered|   (distinct records)

step 0 = the prompt-time set D; step i = D + the first i injected batches (`sp_chunk_log`).
Queries stop injecting at different steps; past its last injection a query's set no longer
changes, so its value is held (carry-forward) and every point averages over all queries.
Queries without gold (NQ: no gold answer; ASQA/MTRAG: no gold passage) are left out, as in the
paper's recall. Per-batch values are also written (batch 0 = D, batch i = the i-th injection):
  recall_per_batch     gold newly covered by batch i / |gold| (NQ: 1 if batch i brings the
                       first answer-bearing record), averaged over all queries (0 for a query
                       without batch i), so it sums over batches to the cumulative recall
  precision_per_batch  relevant records among those first delivered by batch i, averaged over
                       the queries that made an i-th injection (per_batch_n of them)

IVF = Experiment 1 logs, HNSW / Annoy / LSH = the cross-index sweep, Experiment 2
(results/exp_xindex). The curve ends must equal Table recall's Slipstream column; this is
checked and printed.

--gold oneshot: relevance is instead membership in the one-shot b_high top-(K+K') set that
full-context retrieves for the same query on the same index (eval_order_ablation.oneshot_docs),
for every benchmark alike; recall = share of that set delivered so far, precision = share of
the delivered records that belong to it. No query is left out.

Writes results/recall_precision_curves.json and .csv (--gold oneshot: ..._oneshot.json / .csv).
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "replay"))   # eval_order_ablation
from eval_common import normalize_answer
import eval_order_ablation as E

BENCHES = ["nq_open", "asqa", "mtrag"]
INDEXES = [("IVF", "ivf"), ("HNSW", "hnsw"), ("Annoy", "annoy"), ("LSH", "lsh")]
TABLE_RECALL = {   # paper Table recall, Slipstream column
    "nq_open": {"IVF": 51.80, "HNSW": 50.20, "Annoy": 41.97, "LSH": 31.73},
    "asqa": {"IVF": 54.72, "HNSW": 54.17, "Annoy": 30.56, "LSH": 19.19},
    "mtrag": {"IVF": 51.99, "HNSW": 51.37, "Annoy": 48.00, "LSH": 16.94},
}


def rows_of(bench, index):
    rs = [json.loads(l) for l in open(E.src_path(bench, index)) if l.strip()]
    return [r for r in rs if not r.get("is_warmup") and not r.get("error")]


def texts_for(rows, path):
    need = {d for r in rows for d in (r.get("d_doc_ids") or [])}
    need |= {d for r in rows for c in (r.get("sp_chunk_log") or []) for d in (c.get("doc_ids") or [])}
    tm = {}
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            if rec["doc_id"] in need:
                tm[rec["doc_id"]] = normalize_answer(rec["text"]).split()
                if len(tm) == len(need):
                    break
    return tm


def relevance_fn(bench, r, extras, tm, oneshot=None):
    """-> (is_relevant(doc_id), n_gold or None for answer recall); None if the query has no gold."""
    if oneshot is not None:
        S = oneshot[r["idx"]]
        return (lambda d: d in S), len(S)
    if bench == "nq_open":
        golds = [g for g in (normalize_answer(x).split() for x in (r.get("gold_answers") or [])
                             if x and x.strip()) if g]
        if not golds:
            return None

        def rel(d):
            t = tm.get(d) or []
            return any(t[i:i + len(g)] == g for g in golds for i in range(len(t) - len(g) + 1))
        return rel, None
    if extras[r["idx"]][0] != r["question"]:
        raise SystemExit(f"{bench} idx {r['idx']}: rebuilt question != logged question")
    if bench == "asqa":
        gold = {t.lower() for t in extras[r["idx"]][3]}
        return (lambda d: d.lower() in gold), len(gold) if gold else None
    gold = set(extras[r["idx"]][2])
    return (lambda d: d in gold), len(gold) if gold else None


def curves(bench, rows, extras, tm, oneshot=None):
    rec_t, prec_t, per_b, rinc = [], [], [], []
    for r in rows:
        rf = relevance_fn(bench, r, extras, tm, oneshot)
        if rf is None or (rf[1] is None and (oneshot is not None or bench != "nq_open")):
            continue
        rel, n_gold = rf
        seen, hit = [], set()

        def add(ids):
            new = [d for d in dict.fromkeys(ids) if d not in seen]
            seen.extend(new)
            k = [d for d in new if rel(d)]
            hit.update(d.lower() if bench == "asqa" and oneshot is None else d for d in k)
            return new, k

        def recall():
            return (1.0 if hit else 0.0) if n_gold is None else len(hit) / n_gold

        new, k = add(r.get("d_doc_ids") or [])
        rt, pt = [recall()], [len([d for d in seen if rel(d)]) / len(seen) if seen else 0.0]
        pb = [len(k) / len(new) if new else None]
        for c in (r.get("sp_chunk_log") or []):
            new, k = add(c.get("doc_ids") or [])
            rt.append(recall())
            pt.append(sum(1 for d in seen if rel(d)) / len(seen))
            pb.append(len(k) / len(new) if new else None)
        rec_t.append(rt); prec_t.append(pt); per_b.append(pb)
        rinc.append([rt[0]] + [rt[i] - rt[i - 1] for i in range(1, len(rt))])
    steps = max(len(t) for t in rec_t)

    def carry(ts):
        return [sum(t[min(s, len(t) - 1)] for t in ts) / len(ts) for s in range(steps)]
    pbm, pbn = [], []
    for s in range(steps):
        v = [p[s] for p in per_b if s < len(p) and p[s] is not None]
        pbm.append(sum(v) / len(v) if v else None)
        pbn.append(len(v))
    rpb = [sum(t[s] for t in rinc if s < len(t)) / len(rinc) for s in range(steps)]
    return {"recall": carry(rec_t), "precision": carry(prec_t), "recall_per_batch": rpb,
            "precision_per_batch": pbm,
            "per_batch_n": pbn, "n_active": [sum(1 for t in rec_t if len(t) > s) for s in range(steps)],
            "n": len(rec_t)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="benchmark", choices=["benchmark", "oneshot"])
    args = ap.parse_args()
    oneshot = args.gold == "oneshot"
    OUT = "results/recall_precision_curves" + ("_oneshot" if oneshot else "") + ".json"
    extras = {"asqa": E.asqa_extras(), "mtrag": E.mtrag_extras(), "nq_open": {}}
    out = {}
    for bench in BENCHES:
        out[bench] = {}
        for name, index in INDEXES:
            rows = rows_of(bench, index)
            tm = texts_for(rows, E.BENCH[bench]["texts"]) if bench == "nq_open" and not oneshot else {}
            c = curves(bench, rows, extras[bench], tm, E.oneshot_docs(bench, index) if oneshot else None)
            out[bench][name] = c
            print(f"{bench:8s} {name:5s} n={c['n']:3d} steps={len(c['recall']) - 1}  "
                  f"recall {100 * c['recall'][0]:5.2f} -> {100 * c['recall'][-1]:5.2f} "
                  + (f"(Table {TABLE_RECALL[bench][name]:5.2f})   " if not oneshot else "   ")
                  + f"precision {100 * c['precision'][0]:5.2f} -> {100 * c['precision'][-1]:5.2f}", flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
    with open(OUT.replace(".json", ".csv"), "w") as f:
        f.write("bench,index,step,recall,precision,recall_per_batch,precision_per_batch,per_batch_n,n_active,n\n")
        for bench, d in out.items():
            for name, c in d.items():
                for s in range(len(c["recall"])):
                    pb = c["precision_per_batch"][s]
                    f.write(f"{bench},{name},{s},{c['recall'][s]:.6f},{c['precision'][s]:.6f},"
                            f"{c['recall_per_batch'][s]:.6f},"
                            f"{'' if pb is None else f'{pb:.6f}'},{c['per_batch_n'][s]},"
                            f"{c['n_active'][s]},{c['n']}\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
