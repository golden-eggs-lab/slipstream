"""Check that --cpu-search faiss returns what TeleRAG's torch path returns.

For random queries and random sets of "missed" clusters, it compares
RAGAccIndex.search_miss_cpu_faiss (faiss search_preassigned on those lists)
with the original per-cluster scoring (compute_dist_for_single_cluster_cpu),
on the CPU, using the invlist files and the faiss index of one datastore.

Usage: python vllm_e2e/check_cpu_search.py <index_dir> [index_key]
"""
import sys
import time

import faiss
import numpy as np
import torch

from ragacc.index import RAGAccIndex


def main():
    index_dir = sys.argv[1]
    key = sys.argv[2] if len(sys.argv) > 2 else "IVF1024,Flat"
    holder = RAGAccIndex.__new__(RAGAccIndex)
    holder.load_invlist_data(index_dir, key)
    owner = faiss.read_index(f"{index_dir}/{key}.index")
    holder.faiss_cpu = faiss.extract_index_ivf(owner)
    holder.faiss_cpu_centroids = holder.faiss_cpu.quantizer.reconstruct_n(0, holder.faiss_cpu.nlist)
    holder.faiss_cpu.nprobe = holder.faiss_cpu.nlist   # as in RAGAccIndex.__init__

    rng = np.random.default_rng(0)
    nlist, d = holder.faiss_cpu.nlist, holder.faiss_cpu.d
    same, n, t_faiss, t_torch = 0, 0, [], []
    for n_miss in [1, 2, 4, 8, 16, 64]:
        for _ in range(10):
            q = rng.standard_normal(d).astype(np.float32)
            emb = torch.from_numpy(q / np.linalg.norm(q)).reshape(1, -1)
            miss = torch.from_numpy(rng.choice(nlist, n_miss, replace=False))
            t = time.perf_counter()
            _, i_f = holder.search_miss_cpu_faiss(miss, emb, 10)
            t_faiss.append(time.perf_counter() - t)
            t = time.perf_counter()
            parts = [holder.compute_dist_for_single_cluster_cpu(int(c), emb) for c in miss]
            dists = torch.cat([p[0] for p in parts])
            ids = torch.cat([p[1] for p in parts])
            i_t = ids[torch.argsort(-dists)[:10]]
            t_torch.append(time.perf_counter() - t)
            same += i_f.tolist() == i_t.tolist()
            n += 1
    print(f"{index_dir}: faiss == torch top-10 for {same}/{n} (query, missed-set) pairs; "
          f"mean ms faiss {1000 * np.mean(t_faiss):.1f} vs torch (sequential) {1000 * np.mean(t_torch):.1f}")


if __name__ == "__main__":
    main()
