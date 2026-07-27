"""Flat (brute-force) streaming search — fifth index family for paper coverage breadth.

Mirrors the IVF / HNSW / LSH streaming pattern:
  IVF:  state advances by scanning more clusters
  HNSW: state advances by walking more graph nodes
  LSH:  state advances by checking more hash tables
  Flat: state advances by scanning more partitions of the doc list

Pure brute-force search has no internal structure — just sequential scan.
The "streaming primitive" is simply "scan another partition of vectors".

This is the degenerate case of streaming: no algorithmic optimization, just
incremental compute. Quality at full budget = exact (oracle).

State: partition cursor + top-K pool.
Each `advance(N)` scans `N` more vectors and updates top-K via batched IP.
"""
import heapq
import numpy as np


class FlatStreamingState:
    """Stateful brute-force search with sequential partition scan.

    State:
      - emb     : query embedding
      - cursor  : how many vectors have been scanned so far
      - topk    : max-heap of (-dist, doc_id) bounded at top_k_pool
      - vectors : zero-copy view into the corpus (read-only)
      - n_total : total number of vectors

    Distance convention: store `-IP` (smaller = better, for IP metric).
    """

    def __init__(self, query_emb: np.ndarray, vectors: np.ndarray,
                 metric: int = 0, k_pool: int = 4096, scan_order: str = "sequential"):
        """
        scan_order: 'sequential' (in-order partition scan) or 'random' (with fixed seed).
                    Sequential is the canonical "streaming" baseline; random would
                    give less correlated coverage but isn't standard.
        """
        self.q = np.ascontiguousarray(query_emb, dtype=np.float32)
        self.vectors = vectors
        self.n_total = vectors.shape[0]
        self.metric = metric
        self.k_pool = k_pool
        self.cursor = 0
        self.topk: list[tuple[float, int]] = []  # max-heap of (-dist, id)

        if metric == 0:
            self._dist_fn = lambda V: -V @ self.q
        elif metric == 1:
            self._dist_fn = lambda V: np.sum((V - self.q) ** 2, axis=1)
        else:
            raise ValueError(f"Unsupported metric: {metric}")

        # Permutation for scan order
        if scan_order == "sequential":
            self._order = None  # use vectors[start:end] directly (zero-copy)
        elif scan_order == "random":
            rng = np.random.default_rng(42)
            self._order = rng.permutation(self.n_total).astype(np.int64)
        else:
            raise ValueError(f"Unknown scan_order: {scan_order}")

    def _update_topk(self, dist: float, doc_id: int):
        if len(self.topk) < self.k_pool:
            heapq.heappush(self.topk, (-dist, doc_id))
        else:
            worst_neg = self.topk[0][0]
            if -dist > worst_neg:
                heapq.heapreplace(self.topk, (-dist, doc_id))

    def advance(self, n_vectors: int) -> int:
        """Scan `n_vectors` more vectors and update top-K. Vectorized via numpy argpartition."""
        if self.cursor >= self.n_total:
            return 0
        end = min(self.cursor + n_vectors, self.n_total)
        if self._order is None:
            batch = self.vectors[self.cursor:end]
            ids = np.arange(self.cursor, end, dtype=np.int64)
        else:
            ids = self._order[self.cursor:end]
            batch = self.vectors[ids]

        dists = self._dist_fn(batch)  # neg-IP, smaller = better

        # Combine current pool with new batch, take top-k_pool by smallest dist
        if self.topk:
            cur_neg_dists = np.array([nd for nd, _ in self.topk], dtype=np.float32)
            cur_ids = np.array([d for _, d in self.topk], dtype=np.int64)
            all_dists = np.concatenate([-cur_neg_dists, dists])
            all_ids = np.concatenate([cur_ids, ids])
        else:
            all_dists = dists
            all_ids = ids

        if len(all_dists) > self.k_pool:
            top_idx = np.argpartition(all_dists, self.k_pool)[:self.k_pool]
            top_dists = all_dists[top_idx]
            top_ids = all_ids[top_idx]
        else:
            top_dists = all_dists
            top_ids = all_ids

        # Rebuild heap (max-heap on dist via -dist negation)
        self.topk = [(-float(d), int(i)) for d, i in zip(top_dists, top_ids)]
        heapq.heapify(self.topk)

        scanned = end - self.cursor
        self.cursor = end
        return scanned

    def get_topk(self, k: int = 50) -> list[tuple[int, float]]:
        sorted_topk = sorted(self.topk, reverse=True)
        return [(did, -neg_dist) for neg_dist, did in sorted_topk[:k]]


def flat_oracle_topk(vectors: np.ndarray, query: np.ndarray, k: int = 50,
                     metric: int = 0) -> list[tuple[int, float]]:
    """Brute-force top-K (oracle for Flat = exact result at full scan)."""
    if metric == 0:
        sims = vectors @ query.astype(np.float32)
        top = np.argpartition(-sims, k)[:k]
        top = top[np.argsort(-sims[top])]
        return [(int(i), float(-sims[i])) for i in top]
    else:
        d = np.sum((vectors - query) ** 2, axis=1)
        top = np.argpartition(d, k)[:k]
        top = top[np.argsort(d[top])]
        return [(int(i), float(d[i])) for i in top]


if __name__ == "__main__":
    import time
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from hnsw_streaming import open_hnsw_with_views

    print("Loading wiki vectors via HNSW views (zero-copy)...")
    t = time.perf_counter()
    idx, views = open_hnsw_with_views("data/faiss_wiki/index.hnsw")
    print(f"  loaded in {time.perf_counter()-t:.1f}s; ntotal={views['ntotal']:,}, d={views['d']}")
    vectors = views["vectors"]

    rng = np.random.default_rng(0)
    q = rng.standard_normal(views["d"]).astype(np.float32)
    q /= np.linalg.norm(q)

    # Oracle
    print("\n[Brute-force oracle] full scan:")
    t = time.perf_counter()
    oracle = flat_oracle_topk(vectors, q, k=50)
    print(f"  took {(time.perf_counter()-t)*1000:.0f}ms")

    # Streaming with different budgets
    for budget_frac in [0.01, 0.05, 0.1, 0.5, 1.0]:
        budget = int(views["ntotal"] * budget_frac)
        state = FlatStreamingState(q, vectors, k_pool=4096, scan_order="sequential")
        t = time.perf_counter()
        state.advance(budget)
        elapsed = (time.perf_counter() - t) * 1000
        proto = state.get_topk(50)
        oracle_ids = set(d for d, _ in oracle)
        proto_ids = set(d for d, _ in proto)
        overlap = len(oracle_ids & proto_ids)
        print(f"\n  Streaming {budget_frac*100:.0f}% ({budget:,} vectors): "
              f"{elapsed:.0f}ms, top-50 overlap={overlap}/50")
