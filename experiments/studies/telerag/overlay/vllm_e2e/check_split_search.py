"""Check that search_split_start + search_split_finish give search_ragacc's result.

Runs on the CPU: the "GPU" buffer is a CPU tensor holding the clusters a random
prefetch picked. For random queries, merging the split's GPU top-k and final CPU
top-k is compared with the reference: top-k over every prefetched vector plus
every missed probed cluster (what search_ragacc merges).

Usage: python vllm_e2e/check_split_search.py <index_dir> [nprobe] [topk]
"""
import sys

import faiss
import numpy as np
import torch

from ragacc.index import RAGAccIndex


def main():
    index_dir = sys.argv[1]
    nprobe = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    topk = int(sys.argv[3]) if len(sys.argv) > 3 else 7
    key = "IVF1024,Flat"
    h = RAGAccIndex.__new__(RAGAccIndex)
    h.load_invlist_data(index_dir, key)
    owner = faiss.read_index(f"{index_dir}/{key}.index")
    h.faiss_cpu = faiss.extract_index_ivf(owner)
    h.faiss_cpu_centroids = h.faiss_cpu.quantizer.reconstruct_n(0, h.faiss_cpu.nlist)
    h.faiss_cpu.nprobe = h.faiss_cpu.nlist
    rng = np.random.default_rng(0)
    same = n = 0
    for _ in range(40):
        q = rng.standard_normal(h.centroids.shape[1]).astype(np.float32)
        emb = torch.from_numpy(q / np.linalg.norm(q)).reshape(1, -1)
        probed = h.find_clusters(emb, nprobe)[0]
        # prefetch a random part of the probed clusters plus some others
        pre = torch.cat([probed[rng.random(len(probed)) < rng.uniform(0.3, 1.0)],
                         torch.from_numpy(rng.choice(h.centroids.shape[0], 20, replace=False))]).unique()
        rows = torch.cat([torch.arange(*h.cluster_meta[int(c)]) for c in pre])
        h.prefetch_clusters, h.n_prefetch = pre, len(rows)
        h.prefetch_codes_gpu, h.prefetch_ids_gpu = h.list_codes_tab[rows], h.list_ids_tab[rows]
        s = h.search_split_start(emb, topk, nprobe)
        f = h.search_split_finish()
        got = sorted(zip(s["gpu"][0] + f["cpu"][0], s["gpu"][1] + f["cpu"][1]), reverse=True)[:topk]
        pre_set = set(pre.tolist())
        miss = [int(c) for c in probed.tolist() if c not in pre_set]
        ref_rows = torch.cat([rows] + [torch.arange(*h.cluster_meta[c]) for c in miss])
        scores = h.list_codes_tab[ref_rows] @ emb[0]
        ref = h.list_ids_tab[ref_rows][torch.argsort(-scores)[:topk]].tolist()
        same += [i for _, i in got] == ref
        n += 1
    print(f"{index_dir}: split merge == search_ragacc reference for {same}/{n} queries "
          f"(nprobe {nprobe}, top-{topk})")


if __name__ == "__main__":
    main()
