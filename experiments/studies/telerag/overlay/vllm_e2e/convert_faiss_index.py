"""Convert a faiss IndexIVFFlat into TeleRAG's invlist files, on the CPU.

This is the `--from-faiss --save-invlist-data` path of RAGAccIndex, called
without RAGAccIndex.__init__ (which needs a GPU). construct_invlist() and
save_invlist_data() run unchanged. The output directory then holds
{key}.centroids.pt, {key}.list_ids_tab.pt, {key}.list_codes_tab.pt and
{key}.cluster_meta.pt, which `--index-type ragacc --index-load-dir <out>
--index-key <key>` loads.

With --check-queries, it also checks that TeleRAG's cluster selection and
exact in-cluster scoring return the same top-k as faiss at the same nprobe.

Usage:
    python vllm_e2e/convert_faiss_index.py \
        --faiss-index /path/to/slipstream-release/data/faiss_wiki/index.ivf \
        --out-dir /path/to/TeleRAG_data/faiss_wiki \
        --index-key IVF1024,Flat --check-queries 20 --nprobe 64 --topk 3
"""
import argparse
import json
import os
import time

import faiss
import numpy as np
import torch

from ragacc.index import RAGAccIndex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faiss-index", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--index-key", default="IVF1024,Flat")
    ap.add_argument("--check-queries", type=int, default=0,
                    help="Number of NQ questions to compare against faiss (0 = skip).")
    ap.add_argument("--questions",
                    default="/path/to/slipstream-release/results/exp1_main_e2e/nq_open__ours__llama-8b__warm.jsonl",
                    help="jsonl with a 'question' field, used by --check-queries.")
    ap.add_argument("--emb-model", default="BAAI/bge-large-en-v1.5")
    ap.add_argument("--nprobe", type=int, default=64)
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tick = time.time()
    index = faiss.read_index(args.faiss_index)
    ivf = faiss.extract_index_ivf(index)
    quantizer = faiss.downcast_index(ivf.quantizer)
    print(f"read {args.faiss_index} in {time.time() - tick:.0f}s: {type(ivf).__name__} "
          f"d={ivf.d} nlist={ivf.nlist} ntotal={ivf.ntotal} metric={ivf.metric_type} "
          f"quantizer={type(quantizer).__name__}")
    # TeleRAG reads raw float32 codes and ranks clusters by inner product.
    assert isinstance(faiss.downcast_index(ivf), faiss.IndexIVFFlat)
    assert ivf.metric_type == faiss.METRIC_INNER_PRODUCT
    assert isinstance(quantizer, faiss.IndexFlatIP)

    holder = RAGAccIndex.__new__(RAGAccIndex)
    RAGAccIndex.construct_invlist(holder, ivf)
    RAGAccIndex.save_invlist_data(holder, args.out_dir, args.index_key)
    sizes = np.array([e - s for s, e in holder.cluster_meta])
    meta = {
        "source": os.path.abspath(args.faiss_index), "index_key": args.index_key,
        "d": ivf.d, "nlist": ivf.nlist, "ntotal": int(ivf.ntotal),
        "bytes_per_vector": 4 * ivf.d,
        "cluster_size_mean": float(sizes.mean()), "cluster_size_max": int(sizes.max()),
        "total_gb": float(ivf.ntotal * 4 * ivf.d / 2**30),
    }
    with open(os.path.join(args.out_dir, f"{args.index_key}.meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))

    if args.check_queries > 0:
        check(holder, ivf, args)


@torch.inference_mode()
def check(holder, ivf, args):
    """TeleRAG search on the CPU (find_clusters, then the per-cluster exact
    scoring of compute_dist_for_single_cluster_cpu) against faiss search."""
    from sentence_transformers import SentenceTransformer
    with open(args.questions) as f:
        questions = [json.loads(line)["question"] for line in f][:args.check_queries]
    encoder = SentenceTransformer(args.emb_model, device="cpu")
    embs = encoder.encode(questions, normalize_embeddings=True).astype(np.float32)

    ivf.nprobe = args.nprobe
    _, faiss_ids = ivf.search(embs, args.topk)
    same = 0
    for i in range(len(questions)):
        emb = torch.from_numpy(embs[i:i + 1])
        clusters = holder.find_clusters(emb, args.nprobe)[0].tolist()
        parts = [holder.compute_dist_for_single_cluster_cpu(c, emb) for c in clusters]
        dists = torch.cat([p[0] for p in parts])
        ids = torch.cat([p[1] for p in parts])
        top = ids[torch.argsort(-dists)[:args.topk]].tolist()
        same += top == faiss_ids[i].tolist()
    print(f"check: TeleRAG top-{args.topk} == faiss top-{args.topk} at nprobe {args.nprobe} "
          f"for {same}/{len(questions)} questions")


if __name__ == "__main__":
    main()
