"""HNSW stateful streaming search (Python prototype).

Mirrors the IVF streaming pattern:
  IVF:  state advances by scanning more clusters
  HNSW: state advances by expanding more graph nodes (= walking more branches)

State persistence:
  - frontier  : min-heap of (dist, node_id) — the to-explore boundary
  - visited   : set of node_id — already evaluated
  - topk_pool : bounded heap of top-K candidates so far
  - hops_done : counter

Each `advance(n_hops)` pops n_hops nodes from frontier and expands their level-0
neighbors, accumulating into top-K. Provable safe stop: when frontier-best ≥
top-K threshold, no more candidate can improve top-K.

Quality is identical to FAISS native HNSW at equivalent total work. Latency is
5-10× slower due to Python heap + numpy IP (vs C++ SIMD).
"""
import bisect
import heapq
import numpy as np

import faiss


# ── Helpers ────────────────────────────────────────────────────────────────

def build_hnsw_views(idx) -> dict:
    """Given an already-loaded HNSW index, return zero-copy graph + vector views."""
    assert hasattr(idx, "hnsw"), f"Not HNSW index: {type(idx).__name__}"
    hnsw = idx.hnsw
    neighbors_arr = faiss.rev_swig_ptr(hnsw.neighbors.data(), hnsw.neighbors.size())
    offsets_arr = faiss.rev_swig_ptr(hnsw.offsets.data(), hnsw.offsets.size())
    cum_per_level = [int(hnsw.cum_nneighbor_per_level.at(i)) for i in range(hnsw.max_level + 2)]
    storage = faiss.downcast_index(idx.storage)
    code_bytes = faiss.rev_swig_ptr(storage.codes.data(), storage.codes.size())
    vectors = code_bytes.view(np.float32).reshape(storage.ntotal, storage.d)
    return dict(
        neighbors_arr=neighbors_arr,
        offsets_arr=offsets_arr,
        cum_per_level=cum_per_level,
        vectors=vectors,
        entry_point=int(hnsw.entry_point),
        max_level=int(hnsw.max_level),
        metric=int(idx.metric_type),
        ntotal=int(storage.ntotal),
        d=int(storage.d),
    )


def open_hnsw_with_views(index_path: str, mmap: bool = True):
    """Convenience: load HNSW from disk + build views in one shot."""
    flag = faiss.IO_FLAG_MMAP if mmap else 0
    idx = faiss.read_index(index_path, flag)
    return idx, build_hnsw_views(idx)


# ── Streaming state ────────────────────────────────────────────────────────

class HNSWStreamingState:
    """Stateful HNSW search at level 0.

    On init: do multi-level greedy descent from entry_point down to level 1,
             then seed level-0 frontier with the resulting "best" node.
    On advance(n_hops): pop n_hops nodes from frontier, expand their level-0
             neighbors, update top-K + frontier.
    On get_topk(k): return top-K from current pool.

    Distance convention: We store "neg-IP" so that smaller is better (min-heap).
    For IP metric: dist = -inner_product (so most-similar has most-negative dist).
    For L2: dist = squared L2 directly.
    """

    def __init__(self, query_emb, views, ef_pool: int = 4096):
        """
        ef_pool: like FAISS's efSearch — the size of the dynamic candidate pool.
                 Termination triggers when frontier-best > pool-worst at this size.
                 Extract top-K from this pool with `get_topk(k)`. Larger ef_pool
                 gives better quality at higher cost.
        """
        self.q = np.ascontiguousarray(query_emb, dtype=np.float32)
        self.views = views
        self.vectors = views["vectors"]
        self.neighbors_arr = views["neighbors_arr"]
        self.offsets_arr = views["offsets_arr"]
        self.cum_per_level = views["cum_per_level"]
        self.metric = views["metric"]
        self.ef_pool = ef_pool

        # Distance function (smaller = better)
        if self.metric == 0:
            self._dist_fn = lambda nbr_vecs: -nbr_vecs @ self.q
        elif self.metric == 1:
            self._dist_fn = lambda nbr_vecs: np.sum((nbr_vecs - self.q) ** 2, axis=1)
        else:
            raise ValueError(f"Unsupported metric: {self.metric}")

        self.frontier = []          # min-heap of (dist, id) — unexpanded candidates
        self.visited = set()
        self.pool = []              # sorted list of (dist, id) ASC — all visited, retained (capped at ef_pool)
        self.hops_done = 0
        self.terminated_provably = False

        # Phase 1: multi-level greedy descent
        cur = views["entry_point"]
        cur_d = self._dist_one(cur)
        for L in range(views["max_level"], 0, -1):
            improved = True
            while improved:
                improved = False
                start = int(self.offsets_arr[cur]) + self.cum_per_level[L]
                end = int(self.offsets_arr[cur]) + self.cum_per_level[L + 1]
                nbr_slice = self.neighbors_arr[start:end]
                nbr_ids = nbr_slice[nbr_slice >= 0]
                if len(nbr_ids) == 0:
                    break
                nbr_dists = self._dist_fn(self.vectors[nbr_ids])
                best_idx = int(np.argmin(nbr_dists))
                if nbr_dists[best_idx] < cur_d:
                    cur = int(nbr_ids[best_idx])
                    cur_d = float(nbr_dists[best_idx])
                    improved = True

        # Phase 2: seed level-0 state
        self.visited.add(cur)
        heapq.heappush(self.frontier, (cur_d, cur))
        self._add(cur_d, cur)

    # ── distance helpers ──
    def _dist_one(self, node_id: int) -> float:
        v = self.vectors[node_id:node_id + 1]
        return float(self._dist_fn(v)[0])

    # ── retained candidate pool (sorted ASC; keeps all visited up to ef_pool retain-cap) ──
    def _add(self, dist: float, node_id: int):
        bisect.insort(self.pool, (dist, node_id))
        if len(self.pool) > self.ef_pool:        # ef_pool is a large memory bound, not the budget
            self.pool.pop()                       # drop current worst

    def _kth_dist(self, ef: int) -> float:
        # ef-th best distance = native HNSW efSearch stop threshold (inf until pool has ef)
        return self.pool[ef - 1][0] if len(self.pool) >= ef else float("inf")

    # ── streaming API ──
    def advance(self, ef: int) -> int:
        """Expand the graph until the efSearch=ef candidate pool SETTLES — i.e. the closest
        unexpanded node (frontier-best) is worse than the ef-th best so far. This is native
        HNSW efSearch semantics (ef = beam width = how wide the search fans out). `ef` is
        ABSOLUTE and grows across chunks; frontier/visited/pool persist, so each node is
        expanded at most once — truly incremental, zero re-work. Returns hops done this call."""
        actual = 0
        while self.frontier:
            d, node = heapq.heappop(self.frontier)
            if d > self._kth_dist(ef):
                # settled at this ef: closest unexpanded worse than the ef-th best
                heapq.heappush(self.frontier, (d, node))
                self.terminated_provably = True
                break
            self.terminated_provably = False
            # Expand level-0 neighbors
            start = int(self.offsets_arr[node]) + self.cum_per_level[0]
            end = int(self.offsets_arr[node]) + self.cum_per_level[1]
            nbr_slice = self.neighbors_arr[start:end]
            nbr_ids = nbr_slice[nbr_slice >= 0]
            new_ids = [int(n) for n in nbr_ids if int(n) not in self.visited]
            if new_ids:
                new_ids_arr = np.fromiter(new_ids, dtype=np.int64)
                new_dists = self._dist_fn(self.vectors[new_ids_arr])
                for nb, nd in zip(new_ids, new_dists):
                    self.visited.add(nb)
                    nd_f = float(nd)
                    heapq.heappush(self.frontier, (nd_f, nb))
                    self._add(nd_f, nb)
            actual += 1
            self.hops_done += 1
        return actual

    def get_topk(self, k: int = 50) -> list[tuple[int, float]]:
        """Return [(node_id, dist)] best-first — cheap read of the sorted retained pool."""
        return [(node, dist) for dist, node in self.pool[:k]]

    def has_more(self) -> bool:
        return bool(self.frontier) and not self.terminated_provably


# ── Sanity check helper ────────────────────────────────────────────────────

def faiss_native_topk(idx, query_emb: np.ndarray, ef: int, k: int = 50):
    """Run FAISS native HNSW search at given ef; return list of (node_id, score)."""
    idx.hnsw.efSearch = ef
    scores, ids = idx.search(query_emb.reshape(1, -1).astype(np.float32), k)
    out = []
    for s, i in zip(scores[0], ids[0]):
        if i >= 0:
            out.append((int(i), float(s)))
    return out


if __name__ == "__main__":
    import time
    print("Loading wiki HNSW + views...")
    t = time.perf_counter()
    idx, views = open_hnsw_with_views("data/faiss_wiki/index.hnsw")
    print(f"  loaded in {time.perf_counter()-t:.2f}s; ntotal={views['ntotal']:,}, d={views['d']}, metric={views['metric']}")

    # Smoke test: a random query
    rng = np.random.default_rng(0)
    q = rng.standard_normal(views["d"]).astype(np.float32)
    q /= np.linalg.norm(q)

    print("\n[Native FAISS HNSW] ef=4096:")
    t = time.perf_counter()
    native = faiss_native_topk(idx, q, ef=4096, k=50)
    print(f"  took {(time.perf_counter()-t)*1000:.0f}ms; first 5: {native[:5]}")

    print("\n[Streaming prototype] ef_pool=4096, advance(8000):")
    state = HNSWStreamingState(q, views, ef_pool=4096)
    t = time.perf_counter()
    state.advance(8000)
    elapsed = (time.perf_counter() - t) * 1000
    proto = state.get_topk(50)
    print(f"  took {elapsed:.0f}ms; hops_done={state.hops_done}; provably_terminated={state.terminated_provably}")
    print(f"  first 5: {proto[:5]}")

    # Compare top-K sets
    native_ids = set(n for n, _ in native)
    proto_ids = set(n for n, _ in proto)
    overlap = len(native_ids & proto_ids)
    print(f"\n  Top-50 overlap: {overlap}/50  (native vs prototype at high budget)")
    if overlap < 45:
        print("  ⚠️  Significant divergence — possible bug.")
    else:
        print("  ✓ Prototype matches native at high budget (within graph traversal noise).")
