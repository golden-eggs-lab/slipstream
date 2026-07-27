"""LSH (Locality-Sensitive Hashing) stateful streaming search — third index family
prototype for paper coverage breadth.

Mirrors the IVF / HNSW streaming pattern:
  IVF:  state advances by scanning more clusters (cluster-based)
  HNSW: state advances by walking more graph nodes (graph-based)
  LSH:  state advances by checking more hash tables (hash-based)

Multi-table angular LSH:
  - n_tables independent random hyperplane hashing (32 tables, 16-bit each)
  - Per table: hash_int -> list of doc_ids
  - Query computes its hash in each table; bucket(t, q) gives a candidate pool
  - Union across tables = candidate set, scored by full inner-product

Streaming primitive: each `advance(n_tables)` adds N more tables to the union
of checked buckets, monotonically growing the candidate pool.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import faiss

sys.path.insert(0, str(Path(__file__).resolve().parent))


# ── LSH index ─────────────────────────────────────────────────────────────


class LSHIndex:
    """Multi-table angular LSH (random hyperplane bit-sign hashing)."""

    def __init__(self, vectors: np.ndarray, n_tables: int = 32, n_bits: int = 16,
                 seed: int = 42, verbose: bool = True):
        self.n_tables = n_tables
        self.n_bits = n_bits
        self.n_total, self.d = vectors.shape

        rng = np.random.default_rng(seed)
        # Hyperplanes: (n_tables, n_bits, d)
        self.hyperplanes = rng.standard_normal((n_tables, n_bits, self.d)).astype(np.float32)
        self._bit_powers = (1 << np.arange(n_bits, dtype=np.int32)).astype(np.int32)

        # Hash all vectors -> (N, n_tables) int32 codes
        if verbose:
            print(f"  LSH hashing {self.n_total:,} vectors × {n_tables} tables...")
        self.codes = np.empty((self.n_total, n_tables), dtype=np.int32)
        t0 = time.perf_counter()
        for t in range(n_tables):
            # (N, n_bits) = vectors @ H_t.T (BLAS GEMM)
            proj = vectors @ self.hyperplanes[t].T
            bits = (proj > 0).astype(np.int32)
            self.codes[:, t] = bits @ self._bit_powers
            if verbose and (t + 1) % 8 == 0:
                print(f"    table {t+1}/{n_tables}  elapsed={time.perf_counter()-t0:.1f}s")

        # Per-table bucket index: hash_int -> array of doc_ids
        if verbose:
            print(f"  Building bucket indices (this is the slow part)...")
        self.buckets: list[dict[int, np.ndarray]] = []
        t0 = time.perf_counter()
        for t in range(n_tables):
            order = np.argsort(self.codes[:, t], kind="stable")
            sorted_codes = self.codes[order, t]
            uniq, starts = np.unique(sorted_codes, return_index=True)
            ends = np.append(starts[1:], len(sorted_codes))
            bt: dict[int, np.ndarray] = {}
            for h, s, e in zip(uniq, starts, ends):
                bt[int(h)] = order[s:e].astype(np.int64)
            self.buckets.append(bt)
            if verbose and (t + 1) % 8 == 0:
                print(f"    table {t+1}/{n_tables}  elapsed={time.perf_counter()-t0:.1f}s")

    def query_hash(self, q: np.ndarray) -> np.ndarray:
        """Compute (n_tables,) hash codes for a single query."""
        # (n_tables, n_bits) = einsum('tbd,d->tb', H, q)
        proj = np.einsum("tbd,d->tb", self.hyperplanes, q.astype(np.float32))
        bits = (proj > 0).astype(np.int32)
        return bits @ self._bit_powers


# ── Streaming state ───────────────────────────────────────────────────────


class LSHStreamingState:
    """Stateful LSH streaming.

    State:
      - q_codes : (n_tables,) hash codes for query
      - tables_checked : counter
      - candidates : set of doc_ids already evaluated
      - topk_pool : max-heap of (-dist, id) bounded at k_pool
    """

    def __init__(self, query_emb: np.ndarray, lsh: LSHIndex, vectors: np.ndarray,
                 metric: int = 0, k_pool: int = 4096):
        """metric: 0 = inner product (smaller -ip = better), 1 = L2."""
        self.q = np.ascontiguousarray(query_emb, dtype=np.float32)
        self.lsh = lsh
        self.vectors = vectors
        self.metric = metric
        self.k_pool = k_pool

        if metric == 0:
            self._dist_fn = lambda V: -V @ self.q  # smaller = better
        elif metric == 1:
            self._dist_fn = lambda V: np.sum((V - self.q) ** 2, axis=1)
        else:
            raise ValueError(f"unsupported metric: {metric}")

        self.q_codes = self.lsh.query_hash(self.q)
        self.tables_checked = 0
        self.candidates: set[int] = set()
        # topk_pool stores (-dist, id) — max-heap on dist via negation
        import heapq
        self._heappush = heapq.heappush
        self._heapreplace = heapq.heapreplace
        self.topk: list[tuple[float, int]] = []
        self.docs_scored = 0

    def _update_topk(self, dist: float, doc_id: int):
        if len(self.topk) < self.k_pool:
            self._heappush(self.topk, (-dist, doc_id))
        else:
            worst_neg = self.topk[0][0]
            if -dist > worst_neg:  # dist < worst_dist
                self._heapreplace(self.topk, (-dist, doc_id))

    def advance(self, n_tables: int) -> int:
        """Check N more hash tables. Returns number of new candidates scored."""
        new_scored = 0
        for _ in range(n_tables):
            t = self.tables_checked
            if t >= self.lsh.n_tables:
                break
            bucket = self.lsh.buckets[t].get(int(self.q_codes[t]))
            if bucket is None or len(bucket) == 0:
                self.tables_checked += 1
                continue

            # Filter to new (unseen) candidates
            new_mask = np.array([int(b) not in self.candidates for b in bucket], dtype=bool)
            new_ids = bucket[new_mask]
            if len(new_ids):
                # Batch distance compute
                dists = self._dist_fn(self.vectors[new_ids])
                for did, d in zip(new_ids, dists):
                    did_i = int(did)
                    self.candidates.add(did_i)
                    self._update_topk(float(d), did_i)
                new_scored += len(new_ids)
                self.docs_scored += len(new_ids)
            self.tables_checked += 1
        return new_scored

    def get_topk(self, k: int = 50) -> list[tuple[int, float]]:
        """Return [(doc_id, dist)] sorted by dist asc (smallest = best)."""
        sorted_topk = sorted(self.topk, reverse=True)  # by -dist desc = dist asc
        return [(did, -neg_dist) for neg_dist, did in sorted_topk[:k]]


# ── Helpers ────────────────────────────────────────────────────────────────


def build_lsh_from_hnsw_views(views: dict, n_tables: int = 32, n_bits: int = 16,
                              seed: int = 42, sample_n: int = 0) -> LSHIndex:
    """Convenience: reuse zero-copy vectors from HNSW views to build LSH.

    sample_n>0 builds LSH on a random subset (for fast prototyping).
    """
    vectors = views["vectors"]
    if sample_n > 0 and sample_n < vectors.shape[0]:
        rng = np.random.default_rng(seed)
        sample_idx = rng.choice(vectors.shape[0], size=sample_n, replace=False)
        sample_idx.sort()
        vectors = vectors[sample_idx].copy()
    return LSHIndex(vectors, n_tables=n_tables, n_bits=n_bits, seed=seed)


def save_lsh(lsh: LSHIndex, path: str):
    """Save LSH index to disk (pickle). Buckets are large dicts; use protocol 5."""
    import pickle
    with open(path, "wb") as f:
        pickle.dump({
            "n_tables": lsh.n_tables,
            "n_bits": lsh.n_bits,
            "n_total": lsh.n_total,
            "d": lsh.d,
            "hyperplanes": lsh.hyperplanes,
            "codes": lsh.codes,
            "buckets": lsh.buckets,
        }, f, protocol=5)


def load_lsh(path: str) -> LSHIndex:
    """Load LSH index from disk. Returns a fully-initialized LSHIndex."""
    import pickle
    with open(path, "rb") as f:
        d = pickle.load(f)
    # Bypass __init__ — directly populate fields
    obj = LSHIndex.__new__(LSHIndex)
    obj.n_tables = d["n_tables"]
    obj.n_bits = d["n_bits"]
    obj.n_total = d["n_total"]
    obj.d = d["d"]
    obj.hyperplanes = d["hyperplanes"]
    obj.codes = d["codes"]
    obj.buckets = d["buckets"]
    obj._bit_powers = (1 << np.arange(d["n_bits"], dtype=np.int32)).astype(np.int32)
    return obj


def faiss_oracle_topk(vectors: np.ndarray, query: np.ndarray, k: int = 50) -> list[tuple[int, float]]:
    """Brute-force IP top-k against all vectors (oracle)."""
    sims = vectors @ query.astype(np.float32)
    top = np.argpartition(-sims, k)[:k]
    top = top[np.argsort(-sims[top])]
    return [(int(i), float(-sims[i])) for i in top]  # (id, neg_ip), smaller = better


if __name__ == "__main__":
    print("Loading wiki HNSW views (zero-copy vectors)...")
    from hnsw_streaming import open_hnsw_with_views
    t = time.perf_counter()
    idx, views = open_hnsw_with_views("data/faiss_wiki/index.hnsw")
    print(f"  loaded in {time.perf_counter()-t:.1f}s; ntotal={views['ntotal']:,}, d={views['d']}")

    print(f"\nBuilding LSH index (32 tables × 16 bits)...")
    t = time.perf_counter()
    lsh = build_lsh_from_hnsw_views(views, n_tables=32, n_bits=16)
    print(f"  built in {time.perf_counter()-t:.1f}s")

    # Smoke: 1 query
    rng = np.random.default_rng(0)
    q = rng.standard_normal(views["d"]).astype(np.float32)
    q /= np.linalg.norm(q)

    print(f"\n[Streaming LSH] advance(32) - all tables:")
    state = LSHStreamingState(q, lsh, views["vectors"], k_pool=4096)
    t = time.perf_counter()
    state.advance(32)
    print(f"  advance(32): took {(time.perf_counter()-t)*1000:.0f}ms")
    print(f"  tables_checked={state.tables_checked}  docs_scored={state.docs_scored}  candidate_pool_size={len(state.candidates)}")
    proto = state.get_topk(50)
    print(f"  first 5 from top-50: {proto[:5]}")

    print(f"\n[Brute-force oracle] over all {views['ntotal']:,} vectors:")
    t = time.perf_counter()
    oracle = faiss_oracle_topk(views["vectors"], q, k=50)
    print(f"  took {(time.perf_counter()-t)*1000:.0f}ms")
    print(f"  first 5: {oracle[:5]}")

    proto_ids = set(d for d, _ in proto)
    oracle_ids = set(d for d, _ in oracle)
    overlap = len(proto_ids & oracle_ids)
    print(f"\n  Top-50 overlap: {overlap}/50  (LSH 32 tables vs brute-force oracle)")
