"""
Export vectors from Milvus hotpotqa_wiki → build FAISS IVF-Flat index.
Saves:
  data/faiss_wiki/index.ivf          - FAISS IVF index
  data/faiss_wiki/doc_ids.txt        - one doc_id per line (row → doc_id)
  data/faiss_wiki/texts.jsonl        - {doc_id, text} for retrieval results
"""
import json
import os
import sys
import time

import faiss
import numpy as np
from pymilvus import MilvusClient
from tqdm import tqdm

MILVUS_URI   = "http://localhost:19530"
COLLECTION   = "hotpotqa_wiki"
OUT_DIR      = "data/faiss_wiki"
BATCH_SIZE   = 500
DIM          = 1024   # bge-large-en-v1.5
NLIST        = 1024   # IVF clusters (same as Milvus)

os.makedirs(OUT_DIR, exist_ok=True)

from pymilvus import Collection, connections

print("Connecting to Milvus...")
connections.connect(uri=MILVUS_URI)
col = Collection(COLLECTION)
col.load()
total = col.num_entities
print(f"Total vectors: {total}")

# ── Collect all vectors + metadata via iterator ─────────────────────────────
all_vecs   = []
all_ids    = []
all_texts  = []

pbar = tqdm(total=total, desc="Exporting")
it = col.query_iterator(
    expr='doc_id != ""',
    output_fields=["doc_id", "text", "vector"],
    batch_size=BATCH_SIZE,
)
while True:
    res = it.next()
    if not res:
        it.close()
        break
    for r in res:
        all_vecs.append(r["vector"])
        all_ids.append(r["doc_id"])
        all_texts.append({"doc_id": r["doc_id"], "text": r["text"]})
    pbar.update(len(res))
pbar.close()

print(f"Exported {len(all_vecs)} vectors")

# ── Build FAISS IVF-Flat index ─────────────────────────────────────────────
vecs = np.array(all_vecs, dtype=np.float32)
faiss.normalize_L2(vecs)   # cosine via inner product after normalisation

print(f"Training IVF index (nlist={NLIST})...")
quantizer = faiss.IndexFlatIP(DIM)
index = faiss.IndexIVFFlat(quantizer, DIM, NLIST, faiss.METRIC_INNER_PRODUCT)
t0 = time.time()
index.train(vecs)
print(f"Training done in {time.time()-t0:.1f}s")
index.add(vecs)
print(f"Added {index.ntotal} vectors")

# ── Save ────────────────────────────────────────────────────────────────────
idx_path  = os.path.join(OUT_DIR, "index.ivf")
ids_path  = os.path.join(OUT_DIR, "doc_ids.txt")
text_path = os.path.join(OUT_DIR, "texts.jsonl")

faiss.write_index(index, idx_path)
print(f"Index saved: {idx_path}")

with open(ids_path, "w") as f:
    f.write("\n".join(all_ids))
print(f"doc_ids saved: {ids_path}")

with open(text_path, "w") as f:
    for t in all_texts:
        f.write(json.dumps(t, ensure_ascii=False) + "\n")
print(f"texts saved: {text_path}")

print("Done.")
