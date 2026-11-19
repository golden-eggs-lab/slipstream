#!/usr/bin/env python
"""
Experiment 18 (scaling with datastore size) — build stratified downsampled corpora at PipeRAG's
ratios {10%, 35%, 100%} (Figure 4: Small/Medium/Large DB).

  wiki (NQ/ASQA): no category field -> UNIFORM random sample. 100% = existing
    data/faiss_wiki (nlist=1024); build 10% & 35% at the SAME nlist=1024 so that at
    fixed nprobe the scan cost ∝ N (smaller DB -> faster retrieval = the efficiency axis).
    Vectors reconstructed from the existing IVFFlat (stores full vectors).
  mtrag (MTRAG): STRATIFIED by `domain` (4 domains). Rebuild all three sizes
    (10/35/100) at a fixed nlist=512 from the raw npz embeddings for a clean,
    internally-consistent scaling curve.

Nested: 10% ⊂ 35% ⊂ 100% (realistic monotone shrink). Seed=42. ADDITIVE: writes only
under data/exp7_scaling/, touches nothing existing. Resumable (skips an index already built).
Build recipe matches scripts/build_faiss_index.py: normalize_L2 + IVFFlat + inner product.
"""
import os, sys, json, random
import numpy as np
import faiss

OUT = "data/exp7_scaling"
SEED = 42
WIKI_NLIST = 1024
MTRAG_NLIST = 512
os.makedirs(OUT, exist_ok=True)


def build_ivf(vecs, nlist):
    vecs = np.ascontiguousarray(vecs, dtype=np.float32)
    faiss.normalize_L2(vecs)
    dim = vecs.shape[1]
    quant = faiss.IndexFlatIP(dim)
    idx = faiss.IndexIVFFlat(quant, dim, nlist, faiss.METRIC_INNER_PRODUCT)
    print(f"      train IVFFlat nlist={nlist} on {vecs.shape[0]} x {dim} ...", flush=True)
    idx.train(vecs)
    idx.add(vecs)
    return idx


def write_corpus(outdir, sub_vecs, sub_docids, texts_iter, nlist):
    """texts_iter yields (doc_id, json_line_str) for the docs to keep."""
    os.makedirs(outdir, exist_ok=True)
    idxpath = f"{outdir}/index.ivf"
    if os.path.exists(idxpath):
        print(f"    [skip] {idxpath} exists")
        return
    idx = build_ivf(sub_vecs, nlist)
    faiss.write_index(idx, idxpath)
    with open(f"{outdir}/doc_ids.txt", "w") as f:
        f.write("\n".join(sub_docids) + "\n")
    with open(f"{outdir}/texts.jsonl", "w") as f:
        for line in texts_iter:
            f.write(line)
    print(f"    [done] {outdir}: {len(sub_docids)} docs, index+doc_ids+texts written", flush=True)


def do_wiki():
    print("=== WIKI (uniform random, nlist=1024, 100%=existing) ===", flush=True)
    d10 = f"{OUT}/wiki_10"; d35 = f"{OUT}/wiki_35"
    if os.path.exists(f"{d10}/index.ivf") and os.path.exists(f"{d35}/index.ivf"):
        print("  wiki 10/35 already built, skipping.")
        return
    print("  loading data/faiss_wiki/index.ivf (22GB) ...", flush=True)
    index = faiss.read_index("data/faiss_wiki/index.ivf")
    N, dim = index.ntotal, index.d
    print(f"    ntotal={N} dim={dim} nlist={index.nlist}", flush=True)
    print("  make_direct_map + reconstruct_n (all vectors) ...", flush=True)
    index.make_direct_map()
    allvecs = index.reconstruct_n(0, N)          # (N, dim) float32, ~22GB
    del index
    doc_ids = [l.strip() for l in open("data/faiss_wiki/doc_ids.txt")]
    assert len(doc_ids) == N, f"doc_ids {len(doc_ids)} != ntotal {N}"
    rng = random.Random(SEED)
    pos35 = sorted(rng.sample(range(N), int(N * 0.35)))
    pos10 = sorted(rng.sample(pos35, int(N * 0.10)))       # nested 10% ⊂ 35%
    set35 = set(doc_ids[p] for p in pos35)
    set10 = set(doc_ids[p] for p in pos10)
    print(f"    sampled 35%={len(pos35)}  10%={len(pos10)} (nested)", flush=True)
    # one pass over texts.jsonl -> both subset files
    os.makedirs(d10, exist_ok=True); os.makedirs(d35, exist_ok=True)
    t10 = open(f"{d10}/texts.jsonl", "w"); t35 = open(f"{d35}/texts.jsonl", "w")
    n=0
    for line in open("data/faiss_wiki/texts.jsonl"):
        did = json.loads(line)["doc_id"]
        if did in set35: t35.write(line)
        if did in set10: t10.write(line)
        n+=1
        if n % 1000000 == 0: print(f"      texts pass {n}/{N}", flush=True)
    t10.close(); t35.close()
    # indexes + doc_ids
    for pos, dd in [(pos35, d35), (pos10, d10)]:
        idxpath = f"{dd}/index.ivf"
        if os.path.exists(idxpath): print(f"    [skip] {idxpath}"); continue
        sub = build_ivf(allvecs[pos], WIKI_NLIST)
        faiss.write_index(sub, idxpath)
        with open(f"{dd}/doc_ids.txt", "w") as f:
            f.write("\n".join(doc_ids[p] for p in pos) + "\n")
        print(f"    [done] {dd}: {len(pos)} docs", flush=True)
    del allvecs


def do_mtrag():
    print("=== MTRAG (stratified by domain, nlist=512, rebuild 10/35/100) ===", flush=True)
    d = np.load("data/mt_rag_4domains_embeddings.npz", allow_pickle=True)
    emb, texts, meta = d["embeddings"], d["texts"], d["metadata"]
    N = emb.shape[0]
    from collections import defaultdict
    by_dom = defaultdict(list)
    for i, m in enumerate(meta): by_dom[m["domain"]].append(i)
    print("    domains:", {k: len(v) for k, v in by_dom.items()}, flush=True)
    rng = random.Random(SEED)
    # nested per-domain: 100% -> 35% -> 10%
    pos100 = list(range(N))
    pos35, pos10 = [], []
    for dom, idxs in by_dom.items():
        s35 = rng.sample(idxs, int(len(idxs) * 0.35))
        s10 = rng.sample(s35, int(len(idxs) * 0.10))
        pos35 += s35; pos10 += s10
    for frac, pos in [("100", sorted(pos100)), ("35", sorted(pos35)), ("10", sorted(pos10))]:
        outdir = f"{OUT}/mtrag_{frac}"
        idxpath = f"{outdir}/index.ivf"
        if os.path.exists(idxpath): print(f"    [skip] {idxpath}"); continue
        os.makedirs(outdir, exist_ok=True)
        sub = build_ivf(emb[pos], MTRAG_NLIST)
        faiss.write_index(sub, idxpath)
        with open(f"{outdir}/doc_ids.txt", "w") as f:
            f.write("\n".join(meta[p]["doc_id"] for p in pos) + "\n")
        with open(f"{outdir}/texts.jsonl", "w") as f:
            for p in pos:
                m = meta[p]
                f.write(json.dumps({"doc_id": m["doc_id"], "title": m["title"], "text": str(texts[p])}) + "\n")
        print(f"    [done] {outdir}: {len(pos)} docs", flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "mtrag"): do_mtrag()   # cheap first
    if which in ("all", "wiki"):  do_wiki()
    print("=== build_downsampled_corpus DONE ===", flush=True)
