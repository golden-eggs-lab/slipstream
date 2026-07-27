"""Build HNSW index from existing IndexIVFFlat (faiss_wiki / faiss_mtrag).

HNSW gives "best-first by score" graph traversal — natural quality ordering,
unlike IVF's "nearest-centroid first" heuristic. Used for Axis 2 (ordering)
ablation: does HNSW give better quality at same compute budget vs IVF?
"""
import argparse
import time
from pathlib import Path

import faiss
import numpy as np


def extract_embeddings(ivf_index) -> np.ndarray:
    """Extract all stored embeddings from an IndexIVFFlat using reconstruct_n.

    NOTE: A previous version of this used rev_swig_ptr on get_codes(),
    which returns a uint8_t* — that produced corrupted byte-as-float data.
    reconstruct_n() handles type conversion correctly.
    """
    n = ivf_index.ntotal
    d = ivf_index.d
    print(f"  Building direct map for reconstruct_n...")
    t0 = time.perf_counter()
    ivf_index.make_direct_map()
    print(f"  Direct map built in {time.perf_counter()-t0:.0f}s")
    print(f"  Extracting {n:,} × {d}-dim embeddings via reconstruct_n...")
    t0 = time.perf_counter()
    embs = ivf_index.reconstruct_n(0, n).astype(np.float32)
    print(f"  Done in {time.perf_counter()-t0:.0f}s; norm[0]={np.linalg.norm(embs[0]):.4f}")
    if not np.isclose(np.linalg.norm(embs[0]), 1.0, atol=0.01):
        print(f"  WARNING: emb[0] not normalized; HNSW with INNER_PRODUCT may behave oddly")
    return embs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ivf-index", required=True,
                    help="Source IVFFlat index path (e.g., data/faiss_wiki/index.ivf)")
    ap.add_argument("--output", required=True,
                    help="Output HNSW index path (e.g., data/faiss_wiki/index.hnsw)")
    ap.add_argument("--M", type=int, default=32, help="HNSW max neighbors per node")
    ap.add_argument("--ef-construction", type=int, default=200,
                    help="HNSW ef during construction (higher = better quality, slower build)")
    args = ap.parse_args()

    print(f"Loading IVF index: {args.ivf_index}")
    ivf = faiss.read_index(args.ivf_index)
    print(f"  type={type(ivf).__name__}  ntotal={ivf.ntotal:,}  d={ivf.d}  nlist={ivf.nlist}")

    embs = extract_embeddings(ivf)

    print(f"\nBuilding HNSW (M={args.M}, efConstruction={args.ef_construction}, metric=INNER_PRODUCT)...")
    t0 = time.perf_counter()
    # Use INNER_PRODUCT to match the cosine-similarity setup of normalized embeddings.
    # IVFFlat metric=L2 on normalized vectors is RANK-equivalent to inner product,
    # so HNSW IP gives the same rankings as the original IVF.
    hnsw = faiss.IndexHNSWFlat(ivf.d, args.M, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = args.ef_construction
    hnsw.add(embs)
    print(f"  Build done in {time.perf_counter() - t0:.0f}s")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving HNSW: {args.output}")
    faiss.write_index(hnsw, args.output)
    sz = Path(args.output).stat().st_size / 1e9
    print(f"  Size: {sz:.2f} GB")

    # Smoke test
    print(f"\nSmoke test: search with efSearch=64 for first emb")
    hnsw.hnsw.efSearch = 64
    scores, ids = hnsw.search(embs[:1], 5)
    print(f"  Self-query top-5: ids={ids[0]} scores={scores[0]}")


if __name__ == "__main__":
    main()
