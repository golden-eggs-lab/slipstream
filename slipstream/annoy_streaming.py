"""Annoy (random projection forest, tree-based) streaming search — fourth index family.

Mirrors the IVF / HNSW / LSH / Flat streaming pattern:
  IVF:   incremental nprobe (more clusters)
  HNSW:  more graph hops
  LSH:   more hash tables
  Flat:  more partitions
  Annoy: more tree nodes (re-search at increasing search_k)

Annoy = forest of random hyperplane binary trees. Each tree partitions space
by random hyperplanes recursively. Search: priority queue across trees,
expand most promising nodes by distance bound.

Streaming primitive: increase `search_k` (number of nodes to inspect across
the forest). Higher search_k → more candidates evaluated → better recall.
Annoy library doesn't expose stateful traversal, so we use re-search at
increasing search_k (analogous to HNSW legacy mode).

Build cost on 5.4M × 1024d × n_trees=50: ~10-30 min.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
from annoy import AnnoyIndex

sys.path.insert(0, str(Path(__file__).resolve().parent))


def build_annoy_index(vectors: np.ndarray, n_trees: int = 50, metric: str = "dot",
                     verbose: bool = True, n_jobs: int = -1) -> AnnoyIndex:
    """Build Annoy index from numpy vectors.

    metric:
      'dot'        - inner product (for normalized vectors → cosine)
      'angular'    - cosine distance
      'euclidean'  - L2 distance
    n_jobs: number of build threads (-1 = all cores)
    """
    n, d = vectors.shape
    if verbose:
        print(f"  Annoy: building {n_trees} trees over {n:,} × {d}-d vectors (metric={metric})...", flush=True)
    idx = AnnoyIndex(d, metric)

    # Ensure contiguous fp32 for faster Python→C transfer
    if not vectors.flags["C_CONTIGUOUS"] or vectors.dtype != np.float32:
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    t0 = time.perf_counter()
    PROGRESS_STEP = 500_000
    for i in range(n):
        idx.add_item(i, vectors[i])
        if verbose and (i + 1) % PROGRESS_STEP == 0:
            elapsed = time.perf_counter() - t0
            rate = (i + 1) / elapsed
            eta = (n - i - 1) / rate
            print(f"    added {i+1:,}/{n:,} items in {elapsed:.0f}s "
                  f"({rate:.0f} items/s, ETA {eta:.0f}s)", flush=True)
    if verbose:
        print(f"  add_item done in {time.perf_counter()-t0:.0f}s", flush=True)
        print(f"  Building {n_trees} trees (n_jobs={n_jobs})...", flush=True)
    t0 = time.perf_counter()
    idx.build(n_trees, n_jobs=n_jobs)
    if verbose:
        print(f"  build done in {time.perf_counter()-t0:.0f}s", flush=True)
    return idx


class AnnoyStreamingState:
    """Stateful Annoy streaming via re-search at increasing search_k.

    Annoy's search returns top-N candidates after inspecting search_k nodes.
    We use this as the streaming primitive: each `advance` re-runs the search
    at higher search_k, reusing prior candidates (annoy's tree priority queue
    is determined by query — re-running at higher search_k strictly extends
    the prior result).

    This is the "Option B" approximate streaming (similar to HNSW legacy mode).
    """

    def __init__(self, query_emb: np.ndarray, annoy_idx: AnnoyIndex,
                 vectors: np.ndarray, n_pool: int = 4096):
        self.q = query_emb.astype(np.float32)
        self.idx = annoy_idx
        self.vectors = vectors
        self.n_pool = n_pool
        self.last_search_k = 0
        self.topk: list[tuple[int, float]] = []  # [(doc_id, dist)] sorted asc by dist
        # Incremental mode (default ON): only score UNSEEN candidates per advance +
        # accumulate the best pool (matches IVF/HNSW/LSH — no full re-rank each chunk).
        # SKIPPAD_ANNOY_INCR=0 → legacy re-search-and-replace (re-ranks all n_pool every step).
        self._incr = os.environ.get("SKIPPAD_ANNOY_INCR", "1") == "1"
        self.seen: set = set()
        self.pool: list[tuple[float, int]] = []   # accumulating [(ip_score, id)], best n_pool kept

    def advance(self, search_k: int) -> int:
        """Advance to higher search_k. Returns number of NEW candidates added.

        annoy's get_nns_by_vector has no resumable traversal, so the tree walk
        re-runs each call (C++, fast). The expensive part — exact re-ranking — is
        made incremental: only UNSEEN candidates are scored, accumulated into a
        running best-pool (like IVF/HNSW/LSH). Legacy mode (SKIPPAD_ANNOY_INCR=0)
        re-ranks all n_pool every advance (2.5–3.5× slower under fine chunking)."""
        if search_k <= self.last_search_k:
            return 0
        ids = self.idx.get_nns_by_vector(self.q.tolist(), self.n_pool,
                                          search_k=search_k, include_distances=False)
        self.last_search_k = search_k
        if not ids:
            return 0
        if not self._incr:
            ids_arr = np.array(ids, dtype=np.int64)
            dists = -self.vectors[ids_arr] @ self.q  # neg-IP, smaller = better
            order = np.argsort(dists)
            prev_n = len(self.topk)
            self.topk = [(int(ids_arr[i]), float(dists[i])) for i in order[: self.n_pool]]
            return len(self.topk) - prev_n
        # incremental: score only the candidates we have not seen before
        new_ids = [int(i) for i in ids if int(i) not in self.seen]
        if new_ids:
            arr = np.asarray(new_ids, dtype=np.int64)
            ip = self.vectors[arr] @ self.q          # inner product, larger = better
            self.seen.update(new_ids)
            self.pool.extend(zip(ip.tolist(), new_ids))
            self.pool.sort(key=lambda x: x[0], reverse=True)
            if len(self.pool) > self.n_pool:
                self.pool = self.pool[: self.n_pool]
        return len(new_ids)

    def get_topk(self, k: int = 50) -> list[tuple[int, float]]:
        if not self._incr:
            return self.topk[:k]
        return [(i, -s) for s, i in self.pool[:k]]   # (id, dist = -IP) to match legacy format


def save_annoy(idx: AnnoyIndex, path: str):
    """Annoy native save (memory-mappable)."""
    idx.save(path)


def load_annoy(path: str, d: int, metric: str = "dot") -> AnnoyIndex:
    idx = AnnoyIndex(d, metric)
    idx.load(path)
    return idx


# ── Build script (run as __main__) ────────────────────────────────────────


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/faiss_wiki/annoy/annoy_500k_20trees.bin")
    ap.add_argument("--out-idx", default="data/faiss_wiki/annoy/annoy_500k_20trees.idx.npy",
                    help="Save the subsample original-row indices (mapping local→global)")
    ap.add_argument("--n-trees", type=int, default=20)
    ap.add_argument("--metric", default="dot")
    ap.add_argument("--subset-size", type=int, default=500_000,
                    help="Subset size for fast prototyping. 0 = full corpus.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from hnsw_streaming import open_hnsw_with_views

    print("Loading wiki vectors via HNSW views (zero-copy)...")
    t = time.perf_counter()
    idx_hnsw, views = open_hnsw_with_views("data/faiss_wiki/index.hnsw")
    print(f"  loaded in {time.perf_counter()-t:.1f}s; ntotal={views['ntotal']:,}")

    if args.subset_size and args.subset_size < views["ntotal"]:
        rng = np.random.default_rng(args.seed)
        sub_idx = rng.choice(views["ntotal"], size=args.subset_size, replace=False)
        sub_idx.sort()
        vectors = views["vectors"][sub_idx].copy()  # in-memory
        Path(args.out_idx).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out_idx, sub_idx)
        print(f"  subset shape: {vectors.shape}; saved global indices to {args.out_idx}")
    else:
        vectors = views["vectors"]
        sub_idx = None

    annoy_idx = build_annoy_index(vectors, n_trees=args.n_trees, metric=args.metric)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_annoy(annoy_idx, args.out)
    sz = os.path.getsize(args.out) / 1e9
    print(f"\nSaved: {args.out}  ({sz:.2f} GB)")
