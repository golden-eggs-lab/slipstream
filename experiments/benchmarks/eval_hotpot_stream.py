"""
HotpotQA streaming evaluation (bridge + comparison types).

Methods
-------
baseline    FAISS nprobe_low, top-K docs upfront → generate (no injection)
static_seq  FAISS nprobe_high, top-(K+N_DP) docs upfront → generate (no injection)
skippad     TRUE STREAMING:
              D  = stream step1 (nprobe_low,  top-K)  → start generate immediately
              D' = stream step2 (nprobe_high, top-N_DP extra, incremental clusters) → inject

All three methods see the same query; no bridge query (pure ANN streaming like ASQA).
Comparison is: same retrieval query, different nprobe and timing.

HotpotQA Metrics
----------------
EM          Exact match (normalized)
Token-F1    Token-level F1
LLM-Judge   optional (not in this script)
Recall@D    gold supporting_facts titles found in D
Recall@D+D' gold titles found in D ∪ D'

Usage
-----
python scripts/eval_hotpot_stream.py \\
  --method skippad --top-k 2 --top-k-dp 2 \\
  --nprobe-low 1 --nprobe-high 64 \\
  --model /path/to/model --max-model-len 8192 \\
  --max-examples 500 --type bridge
"""
import argparse
import asyncio
import json
import math
import os
import string
import time
from pathlib import Path

import datasets
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent))
import eval_common
from eval_common import (
    BLOCK_SIZE, EMBED_MODEL, MODEL_PATH,
    mean, normalize_answer, exact_match, token_f1, rouge_l,
    run_baseline, run_masked_pad, run_static_rag,
)

# ── Config ─────────────────────────────────────────────────────────────────────

DEFAULT_TOP_K   = 2    # D docs; HotpotQA has 2 gold docs per question
DEFAULT_TOP_KDP = 2    # D' docs to inject
MAX_D_PRIME     = int(os.environ.get("SKIPPAD_MAX_D_PRIME", 64))   # PAD blocks reserved
MAX_TOKENS      = 200
STOP_STRINGS    = ["!!!!", "????"]


# ── Retrieval metrics ──────────────────────────────────────────────────────────

def recall_ci(retrieved_ids: list[str], gold_titles: list[str]) -> float | None:
    if not gold_titles:
        return None
    gold_set = {t.lower() for t in gold_titles}
    ret_set  = {d.lower() for d in retrieved_ids}
    return len(gold_set & ret_set) / len(gold_set)


# ── Text lookup ───────────────────────────────────────────────────────────────

def load_text_map(texts_path: str) -> dict:
    text_map = {}
    with open(texts_path) as f:
        for line in f:
            r = json.loads(line)
            text_map[r["doc_id"]] = r["text"]
    return text_map


def fetch_texts(text_map: dict, doc_ids: list[str]) -> list[dict]:
    return [{"doc_id": d, "text": text_map[d]}
            for d in doc_ids if d in text_map]


# ── FAISS retrieval ─────────────────────────────────────────────────────────────

def is_hnsw(index) -> bool:
    return hasattr(index, "hnsw")


def is_lsh(index) -> bool:
    return hasattr(index, "_lsh_streaming")


def is_annoy(index) -> bool:
    return hasattr(index, "_annoy_streaming")


def is_flat(index) -> bool:
    return getattr(index, "_use_flat", False)


def retrieve_faiss(index, row_to_docid, text_map, encoder,
                   query: str, top_k: int, nprobe: int,
                   exclude_ids: list[str] | None = None) -> list[dict]:
    emb = encoder.encode([query], normalize_embeddings=True).astype(np.float32)
    if is_flat(index):
        from flat_streaming import FlatStreamingState
        vectors = index._hnsw_views["vectors"]
        state = FlatStreamingState(emb[0], vectors, k_pool=4096)
        state.advance(nprobe)
        topk = state.get_topk(top_k + len(exclude_ids or []) + 5)
        indices = [[int(n) for n, _ in topk]]
    elif is_annoy(index):
        from annoy_streaming import AnnoyStreamingState
        vectors = index._hnsw_views["vectors"]
        state = AnnoyStreamingState(emb[0], index._annoy_streaming, vectors, n_pool=4096)
        state.advance(nprobe)
        topk = state.get_topk(top_k + len(exclude_ids or []) + 5)
        indices = [[int(n) for n, _ in topk]]
    elif is_lsh(index):
        from lsh_streaming import LSHStreamingState
        from hnsw_streaming import build_hnsw_views
        if not hasattr(index, "_hnsw_views"):
            index._hnsw_views = build_hnsw_views(index)
        vectors = index._hnsw_views["vectors"]
        state = LSHStreamingState(emb[0], index._lsh_streaming, vectors, k_pool=4096)
        state.advance(nprobe)
        topk = state.get_topk(top_k + len(exclude_ids or []) + 5)
        indices = [[int(n) for n, _ in topk]]
    else:
        if is_hnsw(index):
            index.hnsw.efSearch = nprobe
        else:
            index.nprobe = nprobe
        fetch_k = top_k + len(exclude_ids or []) + 5
        _, indices = index.search(emb, fetch_k)
    exclude_set = set(exclude_ids or [])
    doc_ids = []
    for idx in indices[0]:
        if idx < 0:
            continue
        did = row_to_docid[idx]
        if did not in exclude_set and did not in doc_ids:
            doc_ids.append(did)
        if len(doc_ids) == top_k:
            break
    return fetch_texts(text_map, doc_ids)


def streaming_retrieve_init(index, encoder, query: str) -> dict:
    emb = encoder.encode([query], normalize_embeddings=True).astype(np.float32)
    if is_flat(index):
        from flat_streaming import FlatStreamingState
        vectors = index._hnsw_views["vectors"]
        k_pool = int(os.getenv("SKIPPAD_FLAT_K_POOL", "4096"))
        return {
            "emb": emb, "best": [], "last_nprobe": 0, "nlist": 1 << 31,
            "is_hnsw": False, "is_lsh": False, "is_annoy": False, "is_flat": True,
            "flat_state": FlatStreamingState(emb[0], vectors, k_pool=k_pool, scan_order="sequential"),
        }
    if is_annoy(index):
        from annoy_streaming import AnnoyStreamingState
        vectors = index._hnsw_views["vectors"]
        return {
            "emb": emb, "best": [], "last_nprobe": 0, "nlist": 1 << 31,
            "is_hnsw": False, "is_lsh": False, "is_annoy": True,
            "annoy_state": AnnoyStreamingState(emb[0], index._annoy_streaming, vectors, n_pool=4096),
        }
    if is_lsh(index):
        from lsh_streaming import LSHStreamingState
        from hnsw_streaming import build_hnsw_views
        if not hasattr(index, "_hnsw_views"):
            index._hnsw_views = build_hnsw_views(index)
        vectors = index._hnsw_views["vectors"]
        k_pool = int(os.getenv("SKIPPAD_LSH_K_POOL", "4096"))
        return {
            "emb": emb,
            "best": [],
            "last_nprobe": 0,
            "nlist": 1 << 31,
            "is_hnsw": False,
            "is_lsh": True,
            "lsh_state": LSHStreamingState(emb[0], index._lsh_streaming, vectors, k_pool=k_pool),
        }
    if is_hnsw(index):
        legacy = os.getenv("SKIPPAD_HNSW_LEGACY", "0") == "1"
        state = {
            "emb": emb,
            "best": [],
            "last_nprobe": 0,
            "nlist": 1 << 31,
            "is_hnsw": True,
            "hnsw_legacy": legacy,
        }
        if not legacy:
            from hnsw_streaming import build_hnsw_views, HNSWStreamingState
            if not hasattr(index, "_hnsw_views"):
                index._hnsw_views = build_hnsw_views(index)
            ef_pool = int(os.getenv("SKIPPAD_HNSW_EF_POOL", "4096"))
            state["hnsw_state"] = HNSWStreamingState(emb[0], index._hnsw_views, ef_pool=ef_pool)
        return state
    quantizer = faiss.downcast_index(index.quantizer)
    all_dists, all_centroid_ids = quantizer.search(emb, index.nlist)
    return {
        "emb": emb,
        "all_dists": all_dists,
        "all_centroid_ids": all_centroid_ids,
        "best": [],
        "last_nprobe": 0,
        "nlist": index.nlist,
        "is_hnsw": False,
    }


def streaming_advance(index, state: dict, nprobe: int, top_k_hint: int = 8) -> None:
    """Advance streaming state. IVF: clusters. HNSW: graph hops. LSH: hash tables."""
    if state.get("is_flat"):
        if nprobe <= state["last_nprobe"]:
            return
        delta = nprobe - state["last_nprobe"]
        flat_state = state["flat_state"]
        flat_state.advance(delta)
        pool_size = max(top_k_hint * 4, 32)
        topk = flat_state.get_topk(pool_size)
        state["best"] = [(float(-d), int(n)) for n, d in topk]
        state["last_nprobe"] = nprobe
        return

    if state.get("is_annoy"):
        if nprobe <= state["last_nprobe"]:
            return
        annoy_state = state["annoy_state"]
        annoy_state.advance(nprobe)
        pool_size = max(top_k_hint * 4, 32)
        topk = annoy_state.get_topk(pool_size)
        state["best"] = [(float(-d), int(n)) for n, d in topk]
        state["last_nprobe"] = nprobe
        return

    if state.get("is_lsh"):
        if nprobe <= state["last_nprobe"]:
            return
        delta = nprobe - state["last_nprobe"]
        lsh_state = state["lsh_state"]
        lsh_state.advance(delta)
        pool_size = max(top_k_hint * 4, 32)
        topk = lsh_state.get_topk(pool_size)
        state["best"] = [(float(-d), int(n)) for n, d in topk]
        state["last_nprobe"] = nprobe
        return
    if state.get("is_hnsw"):
        if nprobe <= state["last_nprobe"]:
            return
        delta = nprobe - state["last_nprobe"]
        pool_size = max(top_k_hint * 4, 32)
        if state.get("hnsw_legacy", False):
            index.hnsw.efSearch = nprobe
            scores, ids = index.search(state["emb"], pool_size)
            state["best"] = [(float(s), int(r)) for s, r in zip(scores[0], ids[0]) if r >= 0]
            state["best"].sort(key=lambda x: -x[0])
        else:
            hnsw_state = state["hnsw_state"]
            hnsw_state.advance(delta)
            topk = hnsw_state.get_topk(pool_size)
            state["best"] = [(float(-d), int(n)) for n, d in topk]
        state["last_nprobe"] = nprobe
        return
    nprobe = min(nprobe, state["nlist"])
    if nprobe <= state["last_nprobe"]:
        return
    new_slice = slice(state["last_nprobe"], nprobe)
    new_cids  = state["all_centroid_ids"][:, new_slice].copy()
    new_dists = state["all_dists"][:, new_slice].copy()
    n_new = nprobe - state["last_nprobe"]
    index.nprobe = n_new
    if os.getenv("SKIPPAD_DISABLE_OVERSAMPLE", "0") == "1":
        fetch_k = top_k_hint
        pool_cap = top_k_hint
    else:
        fetch_k = max(top_k_hint * 4, 32)
        pool_cap = max(top_k_hint * 4, 32)
    new_scores, new_ids = index.search_preassigned(
        state["emb"], fetch_k, new_cids, new_dists)
    for score, row_id in zip(new_scores[0], new_ids[0]):
        if row_id >= 0:
            state["best"].append((float(score), int(row_id)))
    state["best"] = sorted(state["best"], key=lambda x: -x[0])[:pool_cap]
    state["last_nprobe"] = nprobe


def streaming_top(state: dict, top_k: int, row_to_docid, text_map) -> list[dict]:
    """Extract top-k from current state pool. No FAISS work."""
    out = []
    for score, row_id in state["best"][:top_k]:
        did = row_to_docid[row_id]
        if did in text_map:
            out.append({"doc_id": did, "text": text_map[did], "score": float(score)})
    return out


def streaming_retrieve_step(index, row_to_docid, text_map, state: dict,
                             nprobe: int, top_k: int) -> list[dict]:
    """Backwards-compat wrapper: advance + top in one call."""
    streaming_advance(index, state, nprobe, top_k_hint=top_k)
    return streaming_top(state, top_k, row_to_docid, text_map)


# ── Per-example evaluation ──────────────────────────────────────────────────────

async def eval_example(
    idx, question, gold_answer, gold_titles,
    engine, tokenizer, index, row_to_docid, text_map, encoder,
    method: str, top_k: int, top_k_dp: int,
    nprobe_low: int, nprobe_high: int,
    dynamic_k_cfg: dict = None,
):
    t_user = time.perf_counter()
    result = {"idx": idx, "question": question, "gold_answer": gold_answer}

    if method == "baseline":
        docs_d = await asyncio.to_thread(
            retrieve_faiss, index, row_to_docid, text_map, encoder,
            question, top_k, nprobe_low)
        if not docs_d:
            return {**result, "skipped": True}

        text, lat = await run_baseline(engine, tokenizer, docs_d, question,
                                       t_user, max_tokens=MAX_TOKENS, stop=STOP_STRINGS)
        d_ids = [d["doc_id"] for d in docs_d]
        result.update({
            "method": "baseline",
            "d_doc_ids": d_ids, "dp_doc_ids": [],
            "answer": text,
            "recall_d":    recall_ci(d_ids, gold_titles),
            "recall_d_dp": recall_ci(d_ids, gold_titles),
            "em":     exact_match(text, gold_answer),
            "tok_f1": token_f1(text, gold_answer),
            **{f"base_{k}": v for k, v in lat.items()},
        })

    elif method == "static_seq":
        docs_all = await asyncio.to_thread(
            retrieve_faiss, index, row_to_docid, text_map, encoder,
            question, top_k + top_k_dp, nprobe_high)
        if not docs_all:
            return {**result, "skipped": True}

        text, lat = await run_static_rag(engine, tokenizer, docs_all, question,
                                         t_user, max_tokens=MAX_TOKENS, stop=STOP_STRINGS)
        all_ids = [d["doc_id"] for d in docs_all]
        result.update({
            "method": "static_seq",
            "d_doc_ids": all_ids, "dp_doc_ids": [],
            "answer": text,
            "recall_d":    recall_ci(all_ids, gold_titles),
            "recall_d_dp": recall_ci(all_ids, gold_titles),
            "em":     exact_match(text, gold_answer),
            "tok_f1": token_f1(text, gold_answer),
            **{f"static_{k}": v for k, v in lat.items()},
        })

    elif method == "skippad":
        # TRUE STREAMING: one centroid precompute, two incremental steps
        from ivf_retrieval import read_k_adaptive_env, apply_kadapt_truncation
        kadapt_cfg = read_k_adaptive_env()

        # Ablation: SKIPPAD_PREFETCH_DP=1 — sync-prefetch full D' BEFORE t_user.
        prefetched_dp_full = None
        if os.getenv("SKIPPAD_PREFETCH_DP", "0") == "1":
            prefetched_dp_full = await asyncio.to_thread(
                retrieve_faiss, index, row_to_docid, text_map, encoder,
                question, top_k + top_k_dp, nprobe_high)
            t_user = time.perf_counter()

        state = await asyncio.to_thread(
            streaming_retrieve_init, index, encoder, question)

        docs_d_pool = await asyncio.to_thread(
            streaming_retrieve_step, index, row_to_docid, text_map, state,
            nprobe_low, top_k)
        if not docs_d_pool:
            return {**result, "skipped": True}

        if kadapt_cfg is not None:
            d_scores = [d.get("score", 0.0) for d in docs_d_pool]
            k_actual = apply_kadapt_truncation(
                d_scores, kadapt_cfg, kadapt_cfg["k_min"], top_k, side="k")
            docs_d = docs_d_pool[:k_actual]
        else:
            docs_d = docs_d_pool
            k_actual = len(docs_d)

        d_ids = [d["doc_id"] for d in docs_d]

        dyn_diag_holder: dict = {}
        kadapt_diag_holder: dict = {"k_actual": k_actual}
        # Branch ③ / ③' EOS-gated truncation + SKIP (see eval_asqa.py docs).
        eos_truncate_enabled = bool(int(os.environ.get("SKIPPAD_EOS_TRUNCATE", "0")))
        eos_event = asyncio.Event() if eos_truncate_enabled else None
        eos_state = {"current_eos_prob": 0.0, "current_step": 0} if eos_truncate_enabled else None
        eos_skip_thresh = float(os.environ.get("SKIPPAD_EOS_SKIP_THRESH", "0.3"))
        truncate_diag = {"action": "none", "truncated_at_nprobe": None,
                         "eos_prob_at_trigger": None}

        async def fetch_dp():
            if top_k_dp <= 0:
                return docs_d
            if prefetched_dp_full is not None:
                d_id_set_pre = set(d_ids)
                dp_pool_pre = [d for d in prefetched_dp_full if d["doc_id"] not in d_id_set_pre][:top_k_dp]
                return docs_d + dp_pool_pre
            if eos_truncate_enabled and eos_event is not None:
                # Incremental retrieve w/ EOS check between chunks (see eval_asqa.py)
                current_np = state.get("last_nprobe", 0) or 0
                # Adaptive chunk step: ~16 chunks across remaining range.
                # Avoids fixed step=8 being too small for large-nprobe families (Annoy).
                eos_check_n = int(os.environ.get("SKIPPAD_EOS_CHECK_N_CHUNKS", "16"))
                eos_check_step = max(1, (nprobe_high - current_np) // eos_check_n)
                docs_merged = None
                while current_np < nprobe_high:
                    if eos_event.is_set():
                        current_eos_p = eos_state.get("current_eos_prob", 0.0)
                        truncate_diag["truncated_at_nprobe"] = current_np
                        truncate_diag["eos_prob_at_trigger"] = current_eos_p
                        if current_eos_p > eos_skip_thresh:
                            truncate_diag["action"] = "skip"
                            return docs_d
                        truncate_diag["action"] = "truncate"
                        docs_merged = streaming_top(state, top_k + top_k_dp,
                                                    row_to_docid, text_map)
                        break
                    next_np = min(current_np + eos_check_step, nprobe_high)
                    docs_merged = await asyncio.to_thread(
                        streaming_retrieve_step, index, row_to_docid, text_map,
                        state, next_np, top_k + top_k_dp)
                    current_np = next_np
            elif dynamic_k_cfg is not None:
                from ivf_retrieval import streaming_retrieve_step_dynamic
                def _step(s, np_, k_):
                    return streaming_retrieve_step(
                        index, row_to_docid, text_map, s, np_, k_)
                docs_merged, diag = await asyncio.to_thread(
                    streaming_retrieve_step_dynamic,
                    _step, state, nprobe_high, top_k + top_k_dp,
                    stable_window=dynamic_k_cfg["stable_window"],
                    step=dynamic_k_cfg["step"],
                    deadline_ms=dynamic_k_cfg["deadline_ms"])
                dyn_diag_holder.update(diag)
            else:
                docs_merged = await asyncio.to_thread(
                    streaming_retrieve_step, index, row_to_docid, text_map, state,
                    nprobe_high, top_k + top_k_dp)
            d_id_set = set(d_ids)
            dp_pool = [d for d in docs_merged if d["doc_id"] not in d_id_set][:top_k_dp]
            if kadapt_cfg is not None and dp_pool:
                dp_scores = [d.get("score", 0.0) for d in dp_pool]
                kp_actual = apply_kadapt_truncation(
                    dp_scores, kadapt_cfg, kadapt_cfg["kp_min"], top_k_dp, side="kp")
                dp = dp_pool[:kp_actual]
                kadapt_diag_holder["kp_actual"] = kp_actual
            else:
                dp = dp_pool
                kadapt_diag_holder["kp_actual"] = len(dp_pool)
            return docs_d + dp

        # Branch ④ (Streaming-driven incremental inject): SKIPPAD_STREAMING_INJECT=1
        streaming_inject = bool(int(os.environ.get("SKIPPAD_STREAMING_INJECT", "0")))
        if streaming_inject:
            from eval_common import run_masked_pad_streaming_inject
            # Chunk granularity for streaming inject. Default = nprobe_low
            # (byte-identical to prior behavior when env unset); override via
            # SKIPPAD_SI_CHUNK_SIZE for the sensitivity study (Experiment 16).
            si_chunk_size = int(os.environ.get("SKIPPAD_SI_CHUNK_SIZE", nprobe_low))
            si_stable_check_step = max(1, si_chunk_size // 2)
            si_stable_window = int(os.environ.get("SKIPPAD_STREAMING_INJECT_STABLE_W", "2"))
            si_max_chunks = int(os.environ.get("SKIPPAD_STREAMING_INJECT_MAX_CHUNKS", "0"))
            si_no_stable = bool(int(os.environ.get("SKIPPAD_STREAMING_INJECT_NO_STABLE", "0")))
            si_gradual_kp = int(os.environ.get("SKIPPAD_STREAMING_INJECT_GRADUAL_KP", "0"))
            si_score_decay = float(os.environ.get(
                "SKIPPAD_STREAMING_INJECT_SCORE_DECAY", "0.0"))
            d_min_score = min((d.get("score", 0.0) for d in docs_d), default=0.0)
            si_diag = {"np_at_stop": None, "stop_reason": None,
                       "chunks_yielded": 0, "stable_history_len": 0}

            async def docs_chunk_gen():
                docs_seen_ids = set(d_ids)
                history = []
                np_since_yield = 0
                chunk_attempt = 0
                current_np = state.get("last_nprobe", 0) or 0
                all_topk = []
                while current_np < nprobe_high:
                    next_np = min(current_np + si_stable_check_step, nprobe_high)
                    np_advanced = next_np - current_np
                    await asyncio.to_thread(
                        streaming_retrieve_step, index, row_to_docid, text_map,
                        state, next_np, top_k + top_k_dp)
                    all_topk = streaming_top(state, top_k + top_k_dp,
                                             row_to_docid, text_map)
                    topk_ids = frozenset(d["doc_id"] for d in all_topk[:top_k + top_k_dp])
                    history.append(topk_ids)
                    current_np = next_np
                    np_since_yield += np_advanced
                    stable_fire = (not si_no_stable and
                                   len(history) > si_stable_window and
                                   all(history[-i] == history[-1]
                                       for i in range(1, si_stable_window + 1)))
                    if (np_since_yield >= si_chunk_size or stable_fire
                            or current_np >= nprobe_high):
                        chunk_attempt += 1
                        i_next = si_diag["chunks_yielded"] + 1  # for gradual K (yield-based)
                        if si_gradual_kp == 3:
                            num_chunks_total = max(1, nprobe_high // nprobe_low)
                            x_target = max(1, (top_k_dp * i_next + num_chunks_total - 1)
                                           // num_chunks_total)
                            x_target = min(x_target, top_k_dp)
                            window_size = top_k + x_target
                            new_docs = [d for d in all_topk[:window_size]
                                        if d["doc_id"] not in docs_seen_ids]
                        else:
                            if si_gradual_kp == 2:
                                num_chunks_total = max(1, nprobe_high // nprobe_low)
                                per_chunk_kp = max(1, (top_k_dp * i_next + num_chunks_total - 1)
                                                   // num_chunks_total)
                            elif si_gradual_kp == 1:
                                per_chunk_kp = i_next
                            else:
                                per_chunk_kp = top_k_dp
                            per_chunk_kp = min(per_chunk_kp, top_k_dp)
                            new_docs = [d for d in all_topk
                                        if d["doc_id"] not in docs_seen_ids][:per_chunk_kp]
                        if si_score_decay > 0.0 and new_docs:
                            threshold = d_min_score * max(0.0,
                                1.0 - chunk_attempt * si_score_decay)
                            new_docs = [d for d in new_docs
                                        if d.get("score", 0.0) >= threshold]
                        if new_docs:
                            yield new_docs
                            docs_seen_ids.update(d["doc_id"] for d in new_docs)
                            si_diag["chunks_yielded"] += 1
                        np_since_yield = 0
                    if si_max_chunks > 0 and si_diag["chunks_yielded"] >= si_max_chunks:
                        si_diag["stop_reason"] = "max_chunks"
                        si_diag["np_at_stop"] = current_np
                        si_diag["stable_history_len"] = len(history)
                        break
                    if stable_fire:
                        si_diag["stop_reason"] = "stable_window"
                        si_diag["np_at_stop"] = current_np
                        si_diag["stable_history_len"] = len(history)
                        break
                else:
                    si_diag["stop_reason"] = "nprobe_high"
                    si_diag["np_at_stop"] = current_np
                    si_diag["stable_history_len"] = len(history)

            text, dp_ids, lat = await run_masked_pad_streaming_inject(
                engine, tokenizer, docs_d, question,
                docs_chunk_gen(), t_user,
                max_d_prime=MAX_D_PRIME, max_tokens=MAX_TOKENS, stop=STOP_STRINGS,
                do_qr=True)
            lat["si_np_at_stop"]     = si_diag["np_at_stop"]
            lat["si_stop_reason"]    = si_diag["stop_reason"]
            lat["si_chunks_yielded"] = si_diag["chunks_yielded"]
            lat["si_chunk_size"]     = si_chunk_size
            lat["si_stable_window"]  = si_stable_window
        else:
            text, dp_ids, lat = await run_masked_pad(
                engine, tokenizer, docs_d, question,
                fetch_dp(), t_user,
                max_d_prime=MAX_D_PRIME, max_tokens=MAX_TOKENS, stop=STOP_STRINGS,
                eos_event=eos_event, eos_state=eos_state)

        all_ids = d_ids + dp_ids
        result.update({
            "method": "skippad",
            "d_doc_ids": d_ids, "dp_doc_ids": dp_ids,
            "answer": text,
            "recall_d":    recall_ci(d_ids, gold_titles),
            "recall_d_dp": recall_ci(all_ids, gold_titles),
            "em":     exact_match(text, gold_answer),
            "tok_f1": token_f1(text, gold_answer),
            **{f"sp_{k}": v for k, v in lat.items()},
        })
        if dyn_diag_holder:
            result.update({f"dyn_{k}": v for k, v in dyn_diag_holder.items()})
        if kadapt_cfg is not None:
            result.update({f"kadapt_{k}": v for k, v in kadapt_diag_holder.items()})
        if eos_truncate_enabled:
            result.update({f"tr_{k}": v for k, v in truncate_diag.items()})

    else:
        raise ValueError(f"Unknown method: {method}")

    return result


# ── Summary ────────────────────────────────────────────────────────────────────

def print_summary(results: list[dict], method: str):
    valid = [r for r in results if not r.get("skipped") and not r.get("error")]
    if not valid:
        print("No valid results.")
        return

    prefix = {"baseline": "base", "static_seq": "static", "skippad": "sp"}.get(method, method)

    em    = mean([r.get("em")          for r in valid])
    f1    = mean([r.get("tok_f1")      for r in valid])
    r_d   = mean([r.get("recall_d")    for r in valid])
    r_dp  = mean([r.get("recall_d_dp") for r in valid])
    ttft  = mean([r.get(f"{prefix}_ttft_ms")       for r in valid])
    uttft = mean([r.get(f"{prefix}_user_ttft_ms")  for r in valid])
    dec   = mean([r.get(f"{prefix}_decode_ms")     for r in valid])
    ngen  = mean([r.get(f"{prefix}_num_generated") for r in valid])
    tps   = mean([
        r[f"{prefix}_num_generated"] / (r[f"{prefix}_decode_ms"] / 1000)
        if r.get(f"{prefix}_decode_ms") and r.get(f"{prefix}_num_generated", 0) > 1
        else None for r in valid
    ])

    print(f"\n=== HotpotQA [{method}] ({len(valid)}/{len(results)} valid) ===")
    print(f"  EM: {em:.3f}  Token-F1: {f1:.3f}")
    print(f"  Recall@D: {r_d:.3f}  Recall@D+D': {r_dp:.3f}")
    print(f"  TTFT: {ttft:.1f}ms  UserTTFT: {uttft:.1f}ms")
    print(f"  Decode: {dec:.0f}ms ({tps:.1f} tok/s, avg {ngen:.1f} tok)")
    if method == "skippad":
        inj  = mean([r.get("sp_inject_offset_ms")         for r in valid])
        frac = mean([r.get("sp_frac_decode_before_inject") for r in valid])
        print(f"  Inject offset: {inj:.1f}ms  frac_before: {frac:.2f}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index",         default="data/faiss_wiki/index.ivf")
    parser.add_argument("--doc-ids",       default="data/faiss_wiki/doc_ids.txt")
    parser.add_argument("--method",        default="skippad",
                        choices=["baseline", "static_seq", "skippad"])
    parser.add_argument("--bench",         default="hotpot", choices=["hotpot", "bamboogle"],
                        help="hotpot: HotpotQA fullwiki validation; bamboogle: Bamboogle test "
                             "(125 two-hop questions, no supporting-fact titles, so recall is None)")
    parser.add_argument("--type",          default="all",
                        choices=["all", "bridge", "comparison"],
                        help="HotpotQA question type filter (default: all)")
    parser.add_argument("--top-k",         type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--top-k-dp",      type=int, default=DEFAULT_TOP_KDP)
    parser.add_argument("--nprobe-low",    type=int, default=1)
    parser.add_argument("--nprobe-high",   type=int, default=64)
    parser.add_argument("--max-examples",  type=int, default=500)
    parser.add_argument("--warmup",        type=int, default=0,
                        help="Tag first N records is_warmup=True so analysis can drop them")
    parser.add_argument("--output",        default=None)
    parser.add_argument("--gpu",           default="0")
    parser.add_argument("--model",         default=None)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--texts",         default="data/faiss_wiki/texts.jsonl",
                        help="Local texts.jsonl for doc text lookup (no Milvus)")
    parser.add_argument("--no-chat-template", action="store_true",
                        help="Use raw prompt (no chat template, no system prompt)")
    parser.add_argument("--stratified-sample", action="store_true",
                        help="Stratified sample by type (bridge/comparison) with seed=42")
    parser.add_argument("--lsh-path", default=None,
                        help="Optional LSH index pickle path. If set, retrieval uses LSH "
                             "(nprobe-low/high are reinterpreted as n_tables_low/high).")
    parser.add_argument("--annoy-path", default=None,
                        help="Optional Annoy index path. Reinterprets nprobe-low/high as search_k.")
    parser.add_argument("--annoy-metric", default="dot")
    parser.add_argument("--use-flat", action="store_true",
                        help="Pure brute-force scan. Reinterprets nprobe-low/high as scan budget (n_vectors).")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)
    if args.no_chat_template:
        eval_common.USE_CHAT_TEMPLATE = False

    print(f"Loading FAISS index: {args.index}")
    index = faiss.read_index(args.index)
    print(f"  {index.ntotal} vectors, type={type(index).__name__}" + (f", nlist={index.nlist}" if hasattr(index, "nlist") else ", HNSW"))

    if args.lsh_path:
        from lsh_streaming import load_lsh
        from hnsw_streaming import build_hnsw_views
        print(f"Loading LSH index: {args.lsh_path}")
        lsh = load_lsh(args.lsh_path)
        print(f"  LSH: n_tables={lsh.n_tables}, n_bits={lsh.n_bits}, n_total={lsh.n_total:,}")
        index._hnsw_views = build_hnsw_views(index)
        index._lsh_streaming = lsh

    if args.annoy_path:
        from annoy_streaming import load_annoy
        from hnsw_streaming import build_hnsw_views
        print(f"Loading Annoy index: {args.annoy_path}")
        annoy_idx = load_annoy(args.annoy_path, d=index.d if hasattr(index, "d") else 1024,
                                metric=args.annoy_metric)
        print(f"  Annoy: n_items={annoy_idx.get_n_items():,}, n_trees={annoy_idx.get_n_trees()}")
        if not hasattr(index, "_hnsw_views"):
            index._hnsw_views = build_hnsw_views(index)
        index._annoy_streaming = annoy_idx

    if args.use_flat:
        from hnsw_streaming import build_hnsw_views
        if not hasattr(index, "_hnsw_views"):
            index._hnsw_views = build_hnsw_views(index)
        print(f"  Flat (brute-force) mode: {index._hnsw_views['ntotal']:,} vectors per query")
        index._use_flat = True

    print("Loading doc_ids...")
    with open(args.doc_ids) as f:
        row_to_docid = [line.strip() for line in f]

    print(f"Loading texts: {args.texts}")
    text_map = load_text_map(args.texts)
    print(f"  {len(text_map)} docs loaded")

    print(f"Loading encoder: {EMBED_MODEL}")
    encoder = SentenceTransformer(EMBED_MODEL)

    model_path = args.model or MODEL_PATH
    print(f"Starting vLLM engine: {model_path.rstrip('/').split('/')[-1]}")
    os.environ["VLLM_USE_V1"] = "1"
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=model_path,
        tensor_parallel_size=args.tp,
        dtype="float16",
        gpu_memory_utilization=0.85,
        max_model_len=args.max_model_len,
        enable_prefix_caching=(
            bool(int(os.environ.get("SKIPPAD_PREFIX_CACHE_FIX", "0")))
            or bool(int(os.environ.get("SKIPPAD_INJECTION_AWARE_APC", "0")))),
    ))
    tokenizer = asyncio.get_event_loop().run_until_complete(engine.get_tokenizer())

    if args.bench == "bamboogle":
        print("Loading Bamboogle test...")
        ds = datasets.load_dataset("chiayewken/bamboogle", split="test")
        examples = [{"question": ex["Question"], "answer": ex["Answer"], "type": "2hop",
                     "supporting_facts": {"title": []}} for ex in ds]
    else:
        print("Loading HotpotQA fullwiki validation...")
        ds = datasets.load_dataset("hotpot_qa", "fullwiki", split="validation")
        examples = list(ds)
    if args.type != "all":
        examples = [ex for ex in examples if ex["type"] == args.type]
    if args.stratified_sample and args.max_examples < len(examples):
        import random
        rng = random.Random(42)
        by_type = {}
        for i, ex in enumerate(examples):
            by_type.setdefault(ex["type"], []).append(i)
        n = args.max_examples
        selected = []
        for t, indices in by_type.items():
            k = round(len(indices) / len(examples) * n)
            selected.extend(rng.sample(indices, min(k, len(indices))))
        rng.shuffle(selected)
        selected = selected[:n]
        examples = [examples[i] for i in selected]
    else:
        examples = examples[:args.max_examples]
    print(f"  {len(examples)} examples  type={args.type}  method={args.method}  "
          f"top_k={args.top_k}  top_k_dp={args.top_k_dp}")
    print(f"  nprobe_low={args.nprobe_low}  nprobe_high={args.nprobe_high}")

    model_tag = model_path.rstrip("/").split("/")[-1].lower().replace(".", "_")
    out_path = (args.output or
                f"results/hotpot_stream/{model_tag}/{args.method}"
                f"_{args.type}_k{args.top_k}_dp{args.top_k_dp}"
                f"_np{args.nprobe_low}_{args.nprobe_high}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    from ivf_retrieval import read_dynamic_k_env
    dynamic_k_cfg = read_dynamic_k_env()
    if dynamic_k_cfg is not None:
        print(f"  Dynamic-K enabled: {dynamic_k_cfg}")

    from eval_common import ResumableJSONL
    saver = ResumableJSONL(out_path)
    if saver.skip_count > 0:
        print(f"  Resume: {saver.skip_count} examples already done in {out_path}, "
              f"skipping to idx={saver.skip_count}")

    async def run_all():
        for i, ex in enumerate(tqdm(examples, desc=args.method)):
            if saver.should_skip(i):
                continue
            question    = ex["question"]
            gold_answer = ex["answer"]
            gold_titles = list(set(ex["supporting_facts"]["title"]))

            try:
                r = await eval_example(
                    i, question, gold_answer, gold_titles,
                    engine, tokenizer, index, row_to_docid, text_map, encoder,
                    method=args.method, top_k=args.top_k, top_k_dp=args.top_k_dp,
                    nprobe_low=args.nprobe_low, nprobe_high=args.nprobe_high,
                    dynamic_k_cfg=dynamic_k_cfg,
                )
            except Exception as e:
                import traceback; traceback.print_exc()
                r = {"idx": i, "question": question, "error": str(e)}
            if i < args.warmup:
                r["is_warmup"] = True
            saver.save(r)

            if (i + 1) % 50 == 0:
                results_so_far = saver.current_results()
                valid = [x for x in results_so_far if not x.get("skipped") and not x.get("error")]
                if valid:
                    em  = mean([x.get("em")          for x in valid])
                    f1  = mean([x.get("tok_f1")      for x in valid])
                    rd  = mean([x.get("recall_d")    for x in valid])
                    rdp = mean([x.get("recall_d_dp") for x in valid])
                    tqdm.write(f"  [{i+1}] EM={em:.3f} F1={f1:.3f} "
                               f"Recall@D={rd:.3f} Recall@D+D'={rdp:.3f}")

    asyncio.get_event_loop().run_until_complete(run_all())
    results = saver.finalize()
    print(f"\nSaved {len(results)} results → {out_path}")
    print_summary(results, args.method)


if __name__ == "__main__":
    main()
