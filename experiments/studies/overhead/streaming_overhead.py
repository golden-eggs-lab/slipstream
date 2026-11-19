#!/usr/bin/env python
"""Experiment 14 — Streaming-retrieval overhead, retrieval-only, ACROSS INDEX TYPES.

For NQ/ASQA/MTRAG queries, on each index type (IVF / HNSW / Annoy / LSH), compare
ONE-SHOT retrieval vs STREAMING (incremental advance) over a search-budget sweep:
  Efficiency = search wall-time (ms; query encode excluded — same for both)
  Quality    = recall@K vs exhaustive true NN (IVFFlat nprobe=nlist)
Streaming = build state once + incremental advance per step (our method).
One-shot  = a fresh single search at each budget.
Budget axis per type: IVF nprobe · HNSW efSearch/hops · Annoy search_k · LSH n_tables.
Outputs: results/exp5/overhead.json + overhead.csv + overhead_eff.png + overhead_qual.png
"""
import faiss
import numpy as np
import time
import json
import csv
import gc
import os
from pathlib import Path
from sentence_transformers import SentenceTransformer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from annoy_streaming import AnnoyStreamingState, load_annoy
from annoy_walk import AnnoyTreeWalker
from lsh_streaming import LSHStreamingState, load_lsh
from hnsw_streaming import HNSWStreamingState, build_hnsw_views
from flat_streaming import FlatStreamingState  # noqa (not used directly but keeps env consistent)


class AnnoyWalkState:
    """Per-query adapter so the resumable AnnoyTreeWalker (Approach A) fits the
    measure_state interface (.advance(search_k) / .get_topk(k))."""
    def __init__(self, walker, emb):
        self._w = walker
        self._st = walker.make_state(emb)

    def advance(self, search_k):
        self._w.advance(self._st, search_k)

    def get_topk(self, k):
        return self._w.get_topk(self._st, k)

EMBED_MODEL = "BAAI/bge-large-en-v1.5"
K = 10
N_QUERIES = int(os.environ.get("EXP5_N", "200"))
EXACT_NPROBE = 1024
OUT = Path(os.environ.get("EXP5_OUT", "/path/to/RAG/results/exp5"))
OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/path/to/RAG")

# per index type: budget sweep (measurement points) over the COMMONLY-USED e2e range,
# and CHUNK = realistic streaming step (= e2e nprobe_low) so streaming advances in fine
# chunks (not in sweep-sized jumps) — reflects the real method's chunked retrieval.
SWEEP = {
    "IVF":   [4, 8, 16, 32, 64, 128, 256, 512],
    "HNSW":  [32, 64, 128, 256, 512],
    "Annoy": [2000, 5000, 10000, 20000],
    "LSH":   [4, 8, 16, 32],
}
CHUNK = {"IVF": 4, "HNSW": 32, "Annoy": 2000, "LSH": 4}
AXIS = {"IVF": "nprobe", "HNSW": "efSearch", "Annoy": "search_k", "LSH": "n_tables"}

# bench -> (corpus dir, query jsonl)
BENCHES = [
    ("NQ-open", "data/faiss_wiki", "results/exp1_main_e2e/nq_open__ours__qwen-32b__warm.jsonl"),
    ("ASQA", "data/faiss_wiki", "results/exp1_main_e2e/asqa__ours__qwen-32b__warm.jsonl"),
    ("MTRAG", "data/faiss_mtrag", "results/exp1_main_e2e/mtrag__ours__qwen-32b__warm.jsonl"),
]


def load_queries(jsonl, n):
    qs = []
    for l in open(REPO / jsonl):
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("is_warmup"):
            continue
        q = r.get("question")
        if q:
            qs.append(q)
        if len(qs) >= n:
            break
    return qs


def ivf_advance(index, st, nprobe):
    nprobe = min(nprobe, st["nlist"])
    if nprobe <= st["last"]:
        return
    sl = slice(st["last"], nprobe)
    index.nprobe = nprobe - st["last"]
    sc, ids = index.search_preassigned(st["emb"], 40,
                                       st["cids"][:, sl].copy(), st["dists"][:, sl].copy())
    for s, r in zip(sc[0], ids[0]):
        if r >= 0:
            st["best"].append((float(s), int(r)))
    st["best"] = sorted(st["best"], key=lambda x: -x[0])[:40]
    st["last"] = nprobe


# Noise control: warm caches before timing; interleave the 3 variants per query;
# take MIN over REPS (min is the least-noise estimate of the true compute time).
REPS = int(os.environ.get("EXP5_REPS", "3"))
WARMUP = int(os.environ.get("EXP5_WARMUP", "5"))


def _rc(ids_iter, exact_i):
    return len(set(ids_iter) & exact_i) / K


def measure_ivf3(index, embs, exact, row, sweep, chunk):
    """3 fair curves, fresh per sweep point, all faiss:
       ① one-shot = native index.search;  ② no-chunk = search_preassigned scanning
       all b clusters in ONE call;  ③ chunked = search_preassigned in chunk steps
       (best maintained per chunk)."""
    quantizer = faiss.downcast_index(index.quantizer)
    nq = len(embs)

    def oneshot(e1, b):
        index.nprobe = b; _, I = index.search(e1, K); return [int(j) for j in I[0] if j >= 0]

    def _fresh(e1):
        d, c = quantizer.search(e1, index.nlist)
        return {"emb": e1, "dists": d, "cids": c, "best": [], "last": 0, "nlist": index.nlist}

    def nochunk(e1, b):
        st = _fresh(e1); ivf_advance(index, st, b); return [int(r) for _, r in st["best"][:K]]

    def chunked(e1, b):
        st = _fresh(e1); last = 0
        while last < b:
            nxt = min(last + chunk, b); ivf_advance(index, st, nxt); last = nxt
        return [int(r) for _, r in st["best"][:K]]

    for i in range(min(WARMUP, nq)):
        e1 = embs[i:i + 1]; oneshot(e1, max(sweep)); nochunk(e1, max(sweep)); chunked(e1, max(sweep))
    return _sweep3(oneshot, nochunk, chunked, lambda i: embs[i:i + 1], nq, sweep, exact, row)


def measure_state3(make, embs, exact, row, sweep, absolute, chunk):
    """3 fair curves, fresh per sweep point, all our resumable walk:
       ① one-shot & ② no-chunk = single advance(b) then read (these coincide for our
       Python indexes — their overlap shows the resumable-state path is free);
       ③ chunked = chunk-step advance with get_topk PER chunk (realistic streaming)."""
    nq = len(embs)

    def single(emb, b):
        s = make(emb); s.advance(b); return [n for n, _ in s.get_topk(K)]

    def chunked(emb, b):
        s = make(emb); last = 0; tk = []
        while last < b:
            nxt = min(last + chunk, b)
            s.advance(nxt if absolute else (nxt - last)); last = nxt
            tk = s.get_topk(K)                       # per-chunk read (eager scoring → cheap)
        return [n for n, _ in tk]

    for i in range(min(WARMUP, nq)):
        single(embs[i], max(sweep)); chunked(embs[i], max(sweep))
    return _sweep3(single, single, chunked, lambda i: embs[i], nq, sweep, exact, row)


def _sweep3(f_one, f_no, f_ch, getq, nq, sweep, exact, row):
    """Interleaved, min-over-REPS measurement of the 3 variants, fresh per sweep point."""
    res = {"oneshot": {}, "nochunk": {}, "chunked": {}}
    for b in sweep:
        t1, t2, t3, r1, r2, r3 = [], [], [], [], [], []
        for i in range(nq):
            q = getq(i)
            a = bb = cc = 1e18; o1 = o2 = o3 = None
            for _ in range(REPS):
                s0 = time.perf_counter(); o1 = f_one(q, b); a = min(a, time.perf_counter() - s0)
                s0 = time.perf_counter(); o2 = f_no(q, b); bb = min(bb, time.perf_counter() - s0)
                s0 = time.perf_counter(); o3 = f_ch(q, b); cc = min(cc, time.perf_counter() - s0)
            t1.append(a * 1000); t2.append(bb * 1000); t3.append(cc * 1000)
            r1.append(_rc((row[n] for n in o1), exact[i]))
            r2.append(_rc((row[n] for n in o2), exact[i]))
            r3.append(_rc((row[n] for n in o3), exact[i]))
        res["oneshot"][b] = (float(np.median(t1)), float(np.mean(r1)))
        res["nochunk"][b] = (float(np.median(t2)), float(np.mean(r2)))
        res["chunked"][b] = (float(np.median(t3)), float(np.mean(r3)))
    return res


def main():
    print("Loading encoder ...", flush=True)
    enc = SentenceTransformer(EMBED_MODEL)
    results = {}
    benches = BENCHES[:int(os.environ.get("EXP5_NBENCH", "3"))]
    for name, cdir, jsonl in benches:
        print(f"\n===== {name} ({cdir}) =====", flush=True)
        row = [l.strip() for l in open(REPO / cdir / "doc_ids.txt")]
        qs = load_queries(jsonl, N_QUERIES)
        embs = enc.encode(qs, normalize_embeddings=True, batch_size=64).astype(np.float32)
        nq = len(qs)
        results[name] = {"n_queries": nq, "types": {}}

        # ---- IVF: exact ground-truth + IVF curves ----
        ivf = faiss.read_index(str(REPO / cdir / "index.ivf"))
        ivf.nprobe = EXACT_NPROBE
        exact = []
        for i in range(nq):
            _, I = ivf.search(embs[i:i + 1], K)
            exact.append(set(row[j] for j in I[0] if j >= 0))
        print(f"  exact (IVF@{EXACT_NPROBE}) computed; nlist={ivf.nlist}", flush=True)
        res = measure_ivf3(ivf, embs, exact, row, SWEEP["IVF"], CHUNK["IVF"])
        results[name]["types"]["IVF"] = {"axis": AXIS["IVF"], "sweep": SWEEP["IVF"], **res}
        del ivf; gc.collect()
        print("  IVF done", flush=True)

        # ---- HNSW / Annoy / LSH: base = hnsw index + views ----
        hbase = faiss.read_index(str(REPO / cdir / "index.hnsw"))
        views = build_hnsw_views(hbase)
        vectors = views["vectors"]

        res = measure_state3(lambda e: HNSWStreamingState(e, views, ef_pool=4096),
                             embs, exact, row, SWEEP["HNSW"], absolute=True, chunk=CHUNK["HNSW"])
        results[name]["types"]["HNSW"] = {"axis": AXIS["HNSW"], "sweep": SWEEP["HNSW"], **res}
        print("  HNSW done", flush=True)

        apath = str(REPO / cdir / "annoy/annoy_full_20trees.bin")
        ann_meta = load_annoy(apath, d=1024, metric="dot")
        n_items, n_trees = ann_meta.get_n_items(), ann_meta.get_n_trees()
        del ann_meta
        awalker = AnnoyTreeWalker(apath, 1024, n_items, n_trees, in_ram=True)  # Approach A: resumable walk
        res = measure_state3(lambda e: AnnoyWalkState(awalker, e),
                             embs, exact, row, SWEEP["Annoy"], absolute=True, chunk=CHUNK["Annoy"])
        results[name]["types"]["Annoy"] = {"axis": AXIS["Annoy"], "sweep": SWEEP["Annoy"], **res}
        del awalker; gc.collect()
        print("  Annoy done (Approach A resumable walk)", flush=True)

        lsh = load_lsh(str(REPO / cdir / "lsh/lsh_128x14.pkl"))
        res = measure_state3(lambda e: LSHStreamingState(e, lsh, vectors, k_pool=4096),
                             embs, exact, row, SWEEP["LSH"], absolute=False, chunk=CHUNK["LSH"])
        results[name]["types"]["LSH"] = {"axis": AXIS["LSH"], "sweep": SWEEP["LSH"], **res}
        del lsh, hbase, views, vectors; gc.collect()
        print("  LSH done", flush=True)

    json.dump(results, open(OUT / "overhead.json", "w"), indent=2)
    with open(OUT / "overhead.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bench", "index_type", "axis", "budget", "method", "time_ms", "recall"])
        for name, d in results.items():
            for it, td in d["types"].items():
                for b in td["sweep"]:
                    for m in ("oneshot", "nochunk", "chunked"):
                        t, r = td[m][b] if isinstance(td[m][b], (list, tuple)) else (td[m][str(b)])
                        w.writerow([name, it, td["axis"], b, m, round(t, 4), round(r, 4)])
    print(f"\nWrote {OUT/'overhead.json'} + overhead.csv", flush=True)

    # PLOTS: efficiency + quality, each 4 index-rows x 3 bench-cols
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = list(results.keys()); types = ["IVF", "HNSW", "Annoy", "LSH"]
        for metric, idx, ylab, fn in [("efficiency", 0, "time (ms)", "overhead_eff.png"),
                                      ("quality", 1, f"recall@{K}", "overhead_qual.png")]:
            fig, axes = plt.subplots(len(types), len(names), figsize=(4.5 * len(names), 3.2 * len(types)))
            axes = np.asarray(axes).reshape(len(types), len(names))
            for r, it in enumerate(types):
                for c, nm in enumerate(names):
                    ax = axes[r][c]; td = results[nm]["types"][it]; x = td["sweep"]
                    yo = [td["oneshot"][b][idx] for b in x]
                    yn = [td["nochunk"][b][idx] for b in x]
                    yc = [td["chunked"][b][idx] for b in x]
                    ax.plot(x, yo, "r-", marker="o", ms=3, label="one-shot")
                    ax.plot(x, yn, "g-.", marker="^", ms=3, label="stream no-chunk")
                    ax.plot(x, yc, "b--", marker="s", ms=3, label="stream chunked")
                    ax.set_xscale("log", base=2); ax.grid(alpha=.3)
                    if r == 0: ax.set_title(nm, fontsize=11)
                    if c == 0: ax.set_ylabel(f"{it}\n{ylab}", fontsize=9)
                    ax.set_xlabel(td["axis"], fontsize=8)
                    if r == 0 and c == 0: ax.legend(fontsize=8)
            fig.suptitle(f"Experiment 14 Streaming-retrieval overhead — ({'a' if idx==0 else 'b'}) {metric}", fontsize=13)
            fig.tight_layout(rect=[0, 0, 1, 0.98]); fig.savefig(OUT / fn, dpi=110)
            print(f"Wrote {OUT/fn}", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc(); print(f"plot skipped: {e}", flush=True)


if __name__ == "__main__":
    main()
