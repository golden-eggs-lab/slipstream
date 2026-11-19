#!/usr/bin/env python3
"""Out-of-order ablation, step 1: recover the ONE-SHOT b_high ranking for every
document Slipstream ever injected.

The problem: a doc injected mid-stream need not appear in the final top-(K+K')
at b_high -- the streaming window churns, so the cumulative injected set is much
larger than K+K' (NQ: K'=2 but up to 8 docs get injected). Ranking by "position
in the final top-(K+K') list" therefore leaves most docs unranked.

The fix used here: re-run the SAME streaming scan out to b_high, but ask the
state for a DEEP pool (top_k_hint -> pool of thousands) instead of top-(K+K').
The scan visits a superset of everything that was ever injected, so every
injected doc is in that pool with its exact FAISS-computed score. Sorting the
injected set by that score is precisely "the order a one-shot b_high retrieval
would have put them in", with no gap and no change to the retrieval config
(vs. inflating K+K', which still has a tail and perturbs the live run).

Writes results/order_ablation/scores__<bench>.jsonl:
  {"idx", "question", "scores": {doc_id: score}, "n_injected", "n_missing"}

Usage:
  python experiments/studies/replay/order_ablation_scores.py --bench nq_open
  python experiments/studies/replay/order_ablation_scores.py --bench hotpot_stream
"""
import argparse, json, os, sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, str(Path(__file__).parent))

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

WIKI = ("data/faiss_wiki/index.ivf", "data/faiss_wiki/doc_ids.txt")
BENCH = {
    # bench -> (ours jsonl, nprobe_high, (index, doc_ids)); nprobe_high from benchmarks.yaml
    "nq_open":        ("results/exp1_main_e2e/nq_open__ours__qwen-32b__warm.jsonl", 64, WIKI),
    "hotpot_stream":  ("results/exp1_main_e2e/hotpot_stream__ours__qwen-32b__warm.jsonl", 64, WIKI),
    "triviaqa":       ("results/exp1_main_e2e/triviaqa__ours__qwen-32b__warm.jsonl", 256, WIKI),
    "asqa":           ("results/exp1_main_e2e/asqa__ours__qwen-32b__warm.jsonl", 64, WIKI),
    "mtrag":          ("results/exp1_main_e2e/mtrag__ours__qwen-32b__warm.jsonl", 256,
                       ("data/faiss_mtrag/index.ivf", "data/faiss_mtrag/doc_ids.txt")),
}
POOL_HINT = 512          # -> pool_cap = 2048 kept candidates (>> anything injected)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=sorted(BENCH))
    ap.add_argument("--index", default=None, help="override the bench's index")
    ap.add_argument("--doc-ids", default=None, help="override the bench's doc_ids")
    ap.add_argument("--out-dir", default="results/order_ablation")
    args = ap.parse_args()

    src, nprobe_high, (idx_path, ids_path) = BENCH[args.bench]
    args.index = args.index or idx_path
    args.doc_ids = args.doc_ids or ids_path
    rows = [json.loads(l) for l in open(src) if l.strip()]
    rows = [r for r in rows if not r.get("is_warmup") and not r.get("error")]
    print(f"{args.bench}: {len(rows)} examples from {src}", flush=True)

    # eval_nq owns the streaming-state implementation; import it *after* the rows
    # load so a bad path fails fast (importing pulls in vLLM, which is slow).
    from eval_nq import streaming_retrieve_init, streaming_advance

    print(f"Loading FAISS index: {args.index}", flush=True)
    index = faiss.read_index(args.index)
    print(f"  {index.ntotal} vectors, nlist={index.nlist}", flush=True)
    with open(args.doc_ids) as f:
        row_to_docid = [line.strip() for line in f]
    print(f"Loading encoder", flush=True)
    encoder = SentenceTransformer("BAAI/bge-large-en-v1.5")

    os.makedirs(args.out_dir, exist_ok=True)
    out_p = f"{args.out_dir}/scores__{args.bench}.jsonl"
    n_missing_total = 0
    with open(out_p, "w") as out:
        for r in tqdm(rows, desc=args.bench):
            injected = [d for c in (r.get("sp_chunk_log") or [])
                        for d in (c.get("doc_ids") or [])]
            want = set(injected) | set(r.get("d_doc_ids") or [])
            state = streaming_retrieve_init(index, encoder, r["question"])
            streaming_advance(index, state, nprobe_high, top_k_hint=POOL_HINT)
            scores = {}
            for score, row_id in state["best"]:
                did = row_to_docid[row_id]
                if did in want and did not in scores:
                    scores[did] = float(score)
            missing = [d for d in want if d not in scores]
            n_missing_total += len(missing)
            out.write(json.dumps({
                "idx": r["idx"], "question": r["question"],
                "scores": scores,
                "n_injected": len(injected),
                "missing": missing,
                "pool_size": len(state["best"]),
            }) + "\n")
    print(f"\nwrote {out_p}   docs unresolved by the deep pool: {n_missing_total}")


if __name__ == "__main__":
    main()
