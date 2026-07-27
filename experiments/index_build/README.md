# index_build — build the ANN indexes / corpora the drivers read

One-time preprocessing that produces the FAISS indexes + document stores the eval drivers load at
run time (paths in the drivers point at these outputs). Not needed once you have a prebuilt index.

| Script | Builds |
|---|---|
| `index_hotpot_wiki.py` | loads the HotpotQA Wikipedia intro paragraphs into a Milvus collection (needs `pymilvus`) |
| `build_faiss_index.py` | exports vectors from that Milvus collection → a FAISS **IVF-Flat** index (needs `pymilvus`) |
| `build_hnsw.py` | builds an **HNSW** index from an existing IVF-Flat (`faiss_wiki` / `faiss_mtrag`) — for the cross-index study |

> Only these two scripts need Milvus (`pip install pymilvus`); running the evals against an already
> built FAISS index does not. Corpus/index output paths are absolute to the original environment —
> adjust them first.
