"""Annoy Approach A: a RESUMABLE pure-Python traversal over annoy's own trees
(parsed from the .bin), matching annoy's get_nns semantics. Validated vs annoy lib.

Node layout (metric='dot', verified): _s = 16 + d*4 bytes; int32 n_descendants(0),
children[2](4,8), float dot_factor(12), float v[d](16). Leaf if n_descendants<=K
(=(_s-4)//4): n_descendants==1 -> item==node_index; else item-id int32[] at offset 4.
Internal: children[2] + split normal v (margin = q·v, query aug-component is 0)."""
import numpy as np
import heapq
import struct


class AnnoyTreeWalker:
    def __init__(self, path, d, n_items, n_trees, vectors=None, in_ram=False):
        self.d = d
        self.n_items = n_items
        # re-rank vectors: gather from the .bin's own item nodes (guaranteed annoy
        # item-id order). `vectors` kept only as an optional override.
        self.vectors = vectors
        self._s = 16 + d * 4
        self._K = (self._s - 4) // 4
        # in_ram: load the whole .bin into RAM (fair warm-vs-warm timing); else mmap (lazy)
        self.buf = np.fromfile(path, dtype=np.uint8) if in_ram else np.memmap(path, dtype=np.uint8, mode="r")
        self.n_nodes = self.buf.shape[0] // self._s
        # strided view of item-node vector bytes -> fast ROW-gather re-rank (item nodes are 0..n_items-1)
        self._ivb = self.buf[:n_items * self._s].reshape(n_items, self._s)[:, 16:16 + d * 4]
        # annoy appends its n_trees roots at the very end of the node array.
        # n_trees MUST be the real root count = annoy's get_n_trees() (passed in).
        self.roots = list(range(self.n_nodes - n_trees, self.n_nodes))

    def _ndesc(self, i):
        o = i * self._s
        return int(self.buf[o:o + 4].view("<i4")[0])

    def _children(self, i):
        o = i * self._s + 4
        c = self.buf[o:o + 8].view("<i4")
        return int(c[0]), int(c[1])

    def _vec(self, i):
        o = i * self._s + 16
        return self.buf[o:o + self.d * 4].view("<f4")

    def _items(self, i, nd):
        o = i * self._s + 4
        return self.buf[o:o + nd * 4].view("<i4")

    def _gather_vecs(self, arr):
        # ROW-gather item vectors from the strided .bin view (annoy item-id order).
        # arr: int64 item ids -> (len, d) float32. Row gather >> byte-level fancy index.
        if self.vectors is not None:
            return self.vectors[arr]
        return np.ascontiguousarray(self._ivb[arr]).view("<f4")   # (len, d*4) uint8 -> (len, d) f4

    def make_state(self, q):
        # max-heap of (priority, node); python heapq is min-heap -> negate priority
        h = [(-1e30, r) for r in self.roots]
        heapq.heapify(h)
        return {"q": np.asarray(q, dtype=np.float32), "h": h,
                "nns": [], "nns_cursor": 0, "best": [], "scored": set()}

    def advance(self, st, search_k):
        """Collect candidates until len(nns) >= search_k, then EAGERLY score the new
        ones (exact dot) into the running best pool — so the rerank cost lands in
        advance (consistent with HNSW/LSH/IVF which score during their advance) and
        get_topk is a cheap read."""
        q, h, nns = st["q"], st["h"], st["nns"]
        while len(nns) < search_k and h:
            negp, i = heapq.heappop(h)
            nd = self._ndesc(i)
            if nd == 1:
                nns.append(i)                       # node index == item id
            elif nd <= self._K:
                nns.extend(int(x) for x in self._items(i, nd))
            else:
                c0, c1 = self._children(i)
                margin = float(self._vec(i) @ q)
                p = -negp
                heapq.heappush(h, (-min(p, +margin), c1))
                heapq.heappush(h, (-min(p, -margin), c0))
        self._score_new(st)                          # EAGER rerank of newly-collected items

    def _score_new(self, st):
        # score only NEW unique items (dedup via scored); merge into running best pool
        new = []
        for it in st["nns"][st["nns_cursor"]:]:
            if it not in st["scored"]:
                st["scored"].add(it)
                new.append(it)
        st["nns_cursor"] = len(st["nns"])
        if new:
            arr = np.asarray(new, dtype=np.int64)
            ip = self._gather_vecs(arr) @ st["q"]
            st["best"].extend(zip(ip.tolist(), new))
            st["best"].sort(key=lambda x: x[0], reverse=True)
            del st["best"][4096:]

    def get_topk(self, st, k):
        # cheap read: best is maintained eagerly during advance
        return [(it, -s) for s, it in st["best"][:k]]


class AnnoyWalkState:
    """Per-query adapter so AnnoyTreeWalker fits the (.advance / .get_topk) per-query
    interface used by the e2e eval streaming path and by the streaming-overhead study's measure_state."""

    def __init__(self, walker, emb):
        self._w = walker
        self._st = walker.make_state(emb)

    def advance(self, search_k):
        self._w.advance(self._st, search_k)

    def get_topk(self, k):
        return self._w.get_topk(self._st, k)


# ───────────────────────── validation on a tiny index ─────────────────────────
if __name__ == "__main__":
    from annoy import AnnoyIndex
    import tempfile, os
    D, N, NT = 16, 2000, 20
    rng = np.random.default_rng(1)
    vecs = rng.standard_normal((N, D)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    path = tempfile.mktemp(suffix=".ann")
    idx = AnnoyIndex(D, "dot")
    for i in range(N):
        idx.add_item(i, vecs[i])
    idx.build(NT); idx.save(path)

    w = AnnoyTreeWalker(path, D, N, NT)          # vectors=None -> gather from .bin
    print(f"_s={w._s} _K={w._K} n_nodes={w.n_nodes} roots={w.roots[:3]}...")
    nq = 200
    qv = rng.standard_normal((nq, D)).astype(np.float32); qv /= np.linalg.norm(qv, axis=1, keepdims=True)
    K = 10
    for sk in [100, 500, 2000, 10000]:
        agree = []
        for j in range(nq):
            lib = set(idx.get_nns_by_vector(qv[j].tolist(), K, search_k=sk))
            st = w.make_state(qv[j]); w.advance(st, sk)
            mine = set(i for i, _ in w.get_topk(st, K))
            agree.append(len(lib & mine) / K)
        print(f"  search_k={sk:>5}: top-{K} agreement walk-vs-annoy = {np.mean(agree):.3f}")
    os.unlink(path)
