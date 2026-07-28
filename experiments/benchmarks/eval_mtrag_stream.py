"""
MT-RAG streaming evaluation: baseline / static_seq / skippad (INPLACE Q re-prefill).

Methods
-------
baseline    FAISS nprobe_low, top-K docs upfront → generate (no injection)
static_seq  FAISS nprobe_high, top-(K+N_DP) docs upfront → wait → generate
piperag     PipeRAG conceptual baseline (multi-round): pipelined stale-prefetch,
              NO inject. Turn N = fresh D_N + STALE D'_{N-1} (prefetched in turn
              N-1) prefilled together → generate. D'_N prefetched off-path for
              turn N+1. Benefit starts turn 1+ (turn 0 = D only).
skippad     TRUE STREAMING: nprobe_low → D → start generate immediately
              nprobe_high (incremental) → D' → inject + Q re-prefill

Dataset: MT-RAG benchmark (human/generation_tasks/RAG.jsonl)
  - ANSWERABLE turns only
  - Query: last user turn text (single-turn retrieval)
  - Gold answer: targets[0]['text']
  - Gold docs: contexts with reference=True

Usage:
  python scripts/eval_mtrag_stream.py \\
    --method skippad --nprobe-low 4 --nprobe-high 64 \\
    --model /path/to/Qwen2.5-32B-Instruct --gpu 1 --max-examples 500
"""
import argparse
import asyncio
import json
import os
import time
import uuid
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent))
import eval_common
from eval_common import (
    BLOCK_SIZE, EMBED_MODEL, MODEL_PATH,
    mean, normalize_answer, exact_match, token_f1,
    run_baseline, run_masked_pad, run_static_rag,
)
from eval_short_qa_common import em_against_any   # EM aligned w/ NQ/TriviaQA (match ANY gold)

# ── Config ─────────────────────────────────────────────────────────────────────

DEFAULT_TOP_K   = 3    # D docs
DEFAULT_TOP_KDP = 2    # D' docs to inject
MAX_D_PRIME     = int(os.environ.get("SKIPPAD_MAX_D_PRIME", 64))   # PAD blocks reserved
MAX_TOKENS      = 200
STOP_STRINGS    = ["!!!!"]

MTRAG_GEN_TASKS = "mt-rag-benchmark/human/generation_tasks/RAG.jsonl"
DEFAULT_INDEX   = "data/faiss_mtrag/index.ivf"
DEFAULT_DOC_IDS = "data/faiss_mtrag/doc_ids.txt"
DEFAULT_TEXTS   = "data/faiss_mtrag/texts.jsonl"


# ── Text lookup (local, no Milvus) ─────────────────────────────────────────────

def load_text_map(texts_path: str) -> dict:
    """Load doc_id → {text, title} from texts.jsonl."""
    text_map = {}
    with open(texts_path) as f:
        for line in f:
            r = json.loads(line)
            text_map[r["doc_id"]] = {"text": r["text"], "title": r.get("title", "")}
    return text_map


def fetch_texts(text_map: dict, doc_ids: list[str]) -> list[dict]:
    return [{"doc_id": d, "text": text_map[d]["text"]}
            for d in doc_ids if d in text_map]


# ── Retrieval metrics ──────────────────────────────────────────────────────────

def recall_ids(retrieved_ids: list[str], gold_ids: list[str]) -> float | None:
    if not gold_ids:
        return None
    gold_set = set(gold_ids)
    return len(gold_set & set(retrieved_ids)) / len(gold_set)


# ── FAISS retrieval ─────────────────────────────────────────────────────────────

def is_lsh(index) -> bool:
    return hasattr(index, "_lsh_streaming")


def is_annoy(index) -> bool:
    return hasattr(index, "_annoy_streaming")


def is_flat(index) -> bool:
    return getattr(index, "_use_flat", False)


def is_hnsw(index) -> bool:
    return hasattr(index, "hnsw")


def _timed_call(fn, *args):
    """Run fn IN-THREAD and return (result, elapsed_ms). Ablation: pure retrieval
    compute time, excluding asyncio event-loop interleaving with decode."""
    _t = time.perf_counter()
    r = fn(*args)
    return r, (time.perf_counter() - _t) * 1000.0


def retrieve_faiss(index, row_to_docid, text_map, encoder,
                   query: str, top_k: int, nprobe: int,
                   exclude_ids: list[str] | None = None,
                   timing: dict | None = None) -> list[dict]:
    # timing (util study): fills embed_ms (GPU query-encode) + search_ms (CPU faiss).
    _t_emb = time.perf_counter()
    emb = encoder.encode([query], normalize_embeddings=True).astype(np.float32)
    _t_srch = time.perf_counter()
    if timing is not None:
        timing['embed_ms'] = (_t_srch - _t_emb) * 1000.0
    if is_flat(index):
        from flat_streaming import FlatStreamingState
        vectors = index._hnsw_views["vectors"]
        state = FlatStreamingState(emb[0], vectors, k_pool=4096)
        state.advance(nprobe)
        topk = state.get_topk(top_k + len(exclude_ids or []) + 5)
        indices = [[int(n) for n, _ in topk]]
    elif is_annoy(index):
        vectors = index._hnsw_views["vectors"]
        if getattr(index, "_annoy_walker", None) is not None:
            from annoy_walk import AnnoyWalkState
            state = AnnoyWalkState(index._annoy_walker, emb[0])     # eager resumable walk (fair w/ ours)
        else:
            from annoy_streaming import AnnoyStreamingState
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
    elif is_hnsw(index) and os.environ.get("SKIPPAD_HNSW_WALK") == "1":
        from hnsw_streaming import HNSWStreamingState, build_hnsw_views   # our Python walk (fair w/ ours)
        if not hasattr(index, "_hnsw_views"):
            index._hnsw_views = build_hnsw_views(index)
        ef_pool = int(os.getenv("SKIPPAD_HNSW_EF_POOL", "4096"))
        state = HNSWStreamingState(emb[0], index._hnsw_views, ef_pool=ef_pool)
        state.advance(nprobe)                                       # absolute efSearch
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
    _docs = fetch_texts(text_map, doc_ids)
    if timing is not None:
        timing['search_ms'] = (time.perf_counter() - _t_srch) * 1000.0
    return _docs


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
        vectors = index._hnsw_views["vectors"]
        if getattr(index, "_annoy_walker", None) is not None:
            from annoy_walk import AnnoyWalkState
            astate = AnnoyWalkState(index._annoy_walker, emb[0])    # eager resumable walk (fair w/ baseline)
        else:
            from annoy_streaming import AnnoyStreamingState
            astate = AnnoyStreamingState(emb[0], index._annoy_streaming, vectors, n_pool=4096)
        return {
            "emb": emb, "best": [], "last_nprobe": 0, "nlist": 1 << 31,
            "is_hnsw": False, "is_lsh": False, "is_annoy": True,
            "annoy_state": astate,
        }
    if is_lsh(index):
        from lsh_streaming import LSHStreamingState
        from hnsw_streaming import build_hnsw_views
        if not hasattr(index, "_hnsw_views"):
            index._hnsw_views = build_hnsw_views(index)
        vectors = index._hnsw_views["vectors"]
        k_pool = int(os.getenv("SKIPPAD_LSH_K_POOL", "4096"))
        return {
            "emb": emb, "best": [], "last_nprobe": 0, "nlist": 1 << 31,
            "is_hnsw": False, "is_lsh": True,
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
            hnsw_state.advance(nprobe)   # absolute efSearch (grows across chunks; native HNSW)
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
    idx, question, gold_answer, gold_doc_ids,
    engine, tokenizer, index, row_to_docid, text_map, encoder,
    method: str, top_k: int, top_k_dp: int,
    nprobe_low: int, nprobe_high: int,
    dp_real_prefix: bool = False, no_q_reprefill: bool = False,
    dynamic_k_cfg: dict = None,
    history: list = None,
    cache_salt: str = None,
    conv_id: str = None,
    piperag_deferred: dict = None,
    ours_prev_docs: dict = None,
):
    """Multi-turn aware: when history is provided, prompt is built as
    [sys][history][docs][query] with history rendered via chat template.
    cache_salt (if provided) shared across all turns of same conversation
    → cross-turn vLLM prefix cache hits on history portion (when
    SKIPPAD_INJECTION_AWARE_APC=1)."""
    if history:
        from eval_common import _split_rag_prompt_with_history
        def _split_with_history(tokenizer, docs, query):
            return _split_rag_prompt_with_history(tokenizer, docs, query, history)
        _split_fn = _split_with_history
    else:
        _split_fn = None
    t_user = time.perf_counter()
    result = {"idx": idx, "question": question, "gold_answer": gold_answer}

    if method == "baseline":
        _d_timing: dict = {}
        docs_d = await asyncio.to_thread(
            retrieve_faiss, index, row_to_docid, text_map, encoder,
            question, top_k, nprobe_low, None, _d_timing)
        if not docs_d:
            return {**result, "skipped": True}
        text, lat = await run_baseline(engine, tokenizer, docs_d, question,
                                       t_user, max_tokens=MAX_TOKENS, stop=STOP_STRINGS,
                                       split_fn=_split_fn,
                                       cache_salt_override=cache_salt)
        d_ids = [d["doc_id"] for d in docs_d]
        result.update({
            "method": "baseline",
            "d_doc_ids": d_ids, "dp_doc_ids": [],
            "answer": text,
            "recall_d":    recall_ids(d_ids, gold_doc_ids),
            "recall_d_dp": recall_ids(d_ids, gold_doc_ids),
            "em":     exact_match(text, gold_answer),
            "tok_f1": token_f1(text, gold_answer),
            # --- utilization study: no D', no overlap (retrieve strictly serial) ---
            "util_embed_ms":     _d_timing.get("embed_ms", 0.0),
            "util_dretrieve_ms": _d_timing.get("search_ms", 0.0),
            "util_prefill_ms":   lat.get("ttft_ms", 0.0),
            "util_decode_ms":    lat.get("decode_ms", 0.0),
            "util_overlap_ms":   0.0,
            **{f"base_{k}": v for k, v in lat.items()},
        })

    elif method == "static_seq":
        # Naive: retrieve D+D' at nprobe_high ON the critical path (no overlap), then
        # prefill all → generate. util study: the full D+D' search is GPU-idle time.
        _d_timing: dict = {}
        docs_all = await asyncio.to_thread(
            retrieve_faiss, index, row_to_docid, text_map, encoder,
            question, top_k + top_k_dp, nprobe_high, None, _d_timing)
        if not docs_all:
            return {**result, "skipped": True}
        text, lat = await run_static_rag(engine, tokenizer, docs_all, question,
                                         t_user, max_tokens=MAX_TOKENS, stop=STOP_STRINGS,
                                         split_fn=_split_fn,
                                         cache_salt_override=cache_salt)
        all_ids = [d["doc_id"] for d in docs_all]
        result.update({
            "method": "static_seq",
            "d_doc_ids": all_ids, "dp_doc_ids": [],
            "answer": text,
            "recall_d":    recall_ids(all_ids, gold_doc_ids),
            "recall_d_dp": recall_ids(all_ids, gold_doc_ids),
            "em":     exact_match(text, gold_answer),
            "tok_f1": token_f1(text, gold_answer),
            # --- utilization study: D+D' retrieved on critical path, NO overlap ---
            "util_embed_ms":     _d_timing.get("embed_ms", 0.0),
            "util_dretrieve_ms": _d_timing.get("search_ms", 0.0),   # CPU, on-path, BIG (D+D')
            "util_prefill_ms":   lat.get("ttft_ms", 0.0),           # GPU, D+D' (big)
            "util_decode_ms":    lat.get("decode_ms", 0.0),
            "util_overlap_ms":   0.0,                               # no concurrent retrieve
            **{f"static_{k}": v for k, v in lat.items()},
        })

    elif method == "piperag":
        # PipeRAG conceptual baseline (multi-round adaptation).
        # PipeRAG pipelines retrieval WITH generation via a STALE query and has
        # NO mid-stream injection. Adapted to multi-turn: the EXTRA docs D' for
        # turn N are prefetched DURING turn N-1 (stale: query = turn N-1's
        # context) and can only be used at turn N's START (prefilled, no inject).
        # So turn N = fresh initial D_N (nprobe_low, on the critical path) +
        # STALE D'_{N-1} (nprobe_high, from the previous turn, already retrieved
        # off-path), prefilled together → generate (NO streaming inject). D'_N is
        # then prefetched off the TTFT path (≈ overlapped with this turn's
        # generation) and stored stale for turn N+1. Turn 0 has no deferred D'
        # → D only (benefit kicks in at turn 1+, matching PipeRAG's stale
        # "second-round" prefetch). vs ours: ours injects FRESH D' this turn and
        # prefills only D (smaller → lower TTFT); piperag prefills D+D'_stale
        # (bigger → higher TTFT) and the D' lags one turn.
        # NOTE: requires --multi_turn + examples sorted by (conv_id, turn);
        # fresh run only (resume loses cross-turn deferred state).
        deferred = (piperag_deferred.get(conv_id, [])
                    if (piperag_deferred is not None and conv_id is not None) else [])
        _d_timing: dict = {}
        docs_d = await asyncio.to_thread(
            retrieve_faiss, index, row_to_docid, text_map, encoder,
            question, top_k, nprobe_low, None, _d_timing)
        if not docs_d:
            return {**result, "skipped": True}
        d_id_set = set(d["doc_id"] for d in docs_d)
        dp_stale = [d for d in deferred if d["doc_id"] not in d_id_set][:top_k_dp]
        docs_all = docs_d + dp_stale
        # PipeRAG design: prefetch D' for the NEXT turn CONCURRENTLY with THIS turn's
        # generation (query = current turn's Q, off the TTFT critical path, stale for
        # N+1). Launched as an asyncio task BEFORE run_static_rag so the CPU faiss
        # search overlaps the GPU decode (util study: overlap_ms = its wall time).
        _pf_timing: dict = {}
        prefetch_task = None
        _pf_t0 = time.perf_counter()
        if piperag_deferred is not None and conv_id is not None and top_k_dp > 0:
            prefetch_task = asyncio.create_task(asyncio.to_thread(
                retrieve_faiss, index, row_to_docid, text_map, encoder,
                question, top_k + top_k_dp, nprobe_high, None, _pf_timing))
        text, lat = await run_static_rag(engine, tokenizer, docs_all, question,
                                         t_user, max_tokens=MAX_TOKENS, stop=STOP_STRINGS,
                                         split_fn=_split_fn,
                                         cache_salt_override=cache_salt)
        _overlap_ms = 0.0
        if prefetch_task is not None:
            docs_next = await prefetch_task
            _overlap_ms = (time.perf_counter() - _pf_t0) * 1000.0   # wall, overlaps decode
            piperag_deferred[conv_id] = docs_next[top_k:top_k + top_k_dp]
        d_ids   = [d["doc_id"] for d in docs_d]
        dp_ids  = [d["doc_id"] for d in dp_stale]
        all_ids = d_ids + dp_ids
        result.update({
            "method": "piperag",
            "d_doc_ids": d_ids, "dp_doc_ids": dp_ids,
            "answer": text,
            "recall_d":    recall_ids(d_ids, gold_doc_ids),
            "recall_d_dp": recall_ids(all_ids, gold_doc_ids),
            "em":     exact_match(text, gold_answer),
            "tok_f1": token_f1(text, gold_answer),
            "pp_n_deferred": len(dp_stale),          # 0 on turn 0 (no benefit yet)
            # --- utilization study (3-stage: GPU embed | CPU retrieve | GPU generate) ---
            "util_embed_ms":      _d_timing.get("embed_ms", 0.0),
            "util_dretrieve_ms":  _d_timing.get("search_ms", 0.0),   # CPU, critical path
            "util_prefill_ms":    lat.get("ttft_ms", 0.0),           # GPU, D+stale-D' (big)
            "util_decode_ms":     lat.get("decode_ms", 0.0),         # GPU
            # overlap = CPU faiss search of the prefetch that runs concurrently with
            # decode (the query-encode is GPU, counted separately). Its wall time
            # (below) confirms it finishes within decode (no critical-path tail).
            "util_overlap_ms":    _pf_timing.get("search_ms", 0.0),  # CPU search overlapping decode
            "util_overlap_embed_ms": _pf_timing.get("embed_ms", 0.0),
            "util_prefetch_wall_ms": _overlap_ms,                    # diag: fits within decode?
            **{f"pp_{k}": v for k, v in lat.items()},
        })

    elif method == "skippad":
        from compactds_retrieval import read_k_adaptive_env, apply_kadapt_truncation
        kadapt_cfg = read_k_adaptive_env()

        # Ablation: SKIPPAD_PREFETCH_DP=1 — sync-prefetch full D' BEFORE t_user.
        prefetched_dp_full = None
        if os.getenv("SKIPPAD_PREFETCH_DP", "0") == "1":
            prefetched_dp_full = await asyncio.to_thread(
                retrieve_faiss, index, row_to_docid, text_map, encoder,
                question, top_k + top_k_dp, nprobe_high)
            t_user = time.perf_counter()

        # util study: time query-encode/init (embed) + the initial nprobe_low D fetch
        # (CPU, critical path). D' is retrieved LATER, off-path, during decode (overlap).
        state, _os_embed_ms = await asyncio.to_thread(
            _timed_call, streaming_retrieve_init, index, encoder, question)
        docs_d_pool, _os_dretrieve_ms = await asyncio.to_thread(
            _timed_call, streaming_retrieve_step, index, row_to_docid, text_map, state,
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

        # Multi-round stale-inject (SKIPPAD_MULTIROUND_STALE_INJECT=1, default OFF).
        # Inject the PREVIOUS round's docs (stale but highly multi-round-correlated) into
        # THIS round's inject stream IN ADDITION to the fresh D'. All off-path → TTFT-
        # lossless; uses injection as "free context" that prefill-bound PipeRAG cannot
        # match (PipeRAG would have to prefill them, paying TTFT). Stale docs fill the
        # FIRST inject chunks (already on hand, top-score first); fresh D' streams after.
        # Single-turn (no conv history) → empty stale → identical to normal ours.
        ours_stale_inject = bool(int(os.environ.get("SKIPPAD_MULTIROUND_STALE_INJECT", "0")))
        stale_chunk_sz = max(1, int(os.environ.get("SKIPPAD_STALE_CHUNK_SIZE", "2")))
        stale_docs = []
        if ours_stale_inject and ours_prev_docs is not None and conv_id is not None:
            _seen0 = set(d_ids)
            stale_docs = sorted(
                [d for d in ours_prev_docs.get(conv_id, []) if d.get("doc_id") not in _seen0],
                key=lambda d: -d.get("score", 0.0))
        # C2 (SKIPPAD_STALE_PREFILL=1): treat injection as ORTHOGONAL to PipeRAG — PREFILL the
        # previous round's stale docs into the prompt (IDENTICAL to PipeRAG's base) and inject
        # ONLY the current round's fresh D'. Isolates injection as a clean additive contribution
        # on top of the PipeRAG baseline. `_own_d` keeps THIS round's own D for the next-round
        # stale carry (so stale doesn't accumulate across rounds).
        _own_d = docs_d
        if stale_docs and bool(int(os.environ.get("SKIPPAD_STALE_PREFILL", "0"))):
            # Prefill EXACTLY top_k_dp stale docs (= PipeRAG's stale-D' budget) so C2's base
            # matches PipeRAG's prompt token-for-token; injection's contribution is then clean.
            docs_d = docs_d + stale_docs[:top_k_dp]
            d_ids = [d["doc_id"] for d in docs_d]
            stale_docs = []
        collected_dp_docs = []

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
                from compactds_retrieval import streaming_retrieve_step_dynamic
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

        streaming_inject = bool(int(os.environ.get("SKIPPAD_STREAMING_INJECT", "0")))
        if streaming_inject:
            from eval_common import run_masked_pad_streaming_inject
            # Chunk granularity for streaming inject. Default = nprobe_low
            # (byte-identical to prior behavior when env unset); override via
            # SKIPPAD_SI_CHUNK_SIZE for Exp6 sensitivity sweep.
            si_chunk_size = int(os.environ.get("SKIPPAD_SI_CHUNK_SIZE", nprobe_low))
            si_stable_check_step = max(1, si_chunk_size // 2)
            si_stable_window = int(os.environ.get("SKIPPAD_STREAMING_INJECT_STABLE_W", "2"))
            si_max_chunks = int(os.environ.get("SKIPPAD_STREAMING_INJECT_MAX_CHUNKS", "0"))
            si_no_stable = bool(int(os.environ.get("SKIPPAD_STREAMING_INJECT_NO_STABLE", "0")))
            si_gradual_kp = int(os.environ.get("SKIPPAD_STREAMING_INJECT_GRADUAL_KP", "0"))
            si_score_decay = float(os.environ.get(
                "SKIPPAD_STREAMING_INJECT_SCORE_DECAY", "0.0"))
            d_min_score = min((d.get("score", 0.0) for d in docs_d), default=0.0)
            # Ablation (w/o periodic injection): TRUE w/o streaming&chunk — one fresh blocking search at
            # nprobe_high (no resumable state / mid-flight return), single inject.
            # Switchable, default OFF. APC-safe path (works on multi-turn).
            si_wo_streaming = bool(int(os.environ.get("SKIPPAD_WO_STREAMING", "0")))
            si_diag = {"np_at_stop": None, "stop_reason": None,
                       "chunks_yielded": 0, "stable_history_len": 0,
                       "retrieve_ms": 0.0,   # pure FAISS D' search wall-time (active compute)
                       # util study: wall timestamps of first/last D' step during decode.
                       # span = last-first tells whether retrieval finishes early (then CPU
                       # idle) or spans the whole decode (CPU busy throughout).
                       "first_step_wall": None, "last_step_wall": None}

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
                    _, _ms = await asyncio.to_thread(
                        _timed_call, streaming_retrieve_step, index, row_to_docid,
                        text_map, state, next_np, top_k + top_k_dp)
                    si_diag["retrieve_ms"] += _ms
                    _nw = time.perf_counter()
                    if si_diag["first_step_wall"] is None:
                        si_diag["first_step_wall"] = _nw
                    si_diag["last_step_wall"] = _nw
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

            async def docs_chunk_gen_single():
                # TRUE w/o-streaming&chunk (ablation): ONE fresh blocking retrieve_faiss at
                # nprobe_high — no resumable state, no mid-flight return — yield full D'
                # ONCE. APC-safe path (does not hang). Switchable, default OFF.
                docs_high, _ms = await asyncio.to_thread(
                    _timed_call, retrieve_faiss, index, row_to_docid, text_map, encoder,
                    question, top_k + top_k_dp, nprobe_high)
                si_diag["retrieve_ms"] = _ms
                d_id_set = set(d_ids)
                dp = [d for d in docs_high if d["doc_id"] not in d_id_set][:top_k_dp]
                si_diag["np_at_stop"]  = nprobe_high
                si_diag["stop_reason"] = "wo_streaming_single"
                if dp:
                    yield dp
                    si_diag["chunks_yielded"] = 1

            _base_gen = docs_chunk_gen_single() if si_wo_streaming else docs_chunk_gen()
            if ours_stale_inject and ours_prev_docs is not None and conv_id is not None:
                # Prepend the previous round's stale docs (chunked, top-score first), then
                # the fresh D' chunks; collect the fresh docs to carry to the next round.
                async def _augmented_gen():
                    seen = set(d_ids)
                    for _i in range(0, len(stale_docs), stale_chunk_sz):
                        ch = [d for d in stale_docs[_i:_i + stale_chunk_sz]
                              if d["doc_id"] not in seen]
                        if ch:
                            seen.update(d["doc_id"] for d in ch)
                            yield ch
                    async for ch in _base_gen:
                        ch = [d for d in ch if d["doc_id"] not in seen]
                        if ch:
                            seen.update(d["doc_id"] for d in ch)
                            collected_dp_docs.extend(ch)
                            yield ch
                _chunk_gen = _augmented_gen()
            else:
                _chunk_gen = _base_gen
            text, dp_ids, lat = await run_masked_pad_streaming_inject(
                engine, tokenizer, docs_d, question,
                _chunk_gen, t_user,
                max_d_prime=MAX_D_PRIME, max_tokens=MAX_TOKENS, stop=STOP_STRINGS,
                do_qr=(not no_q_reprefill),
                split_fn=_split_fn,
                cache_salt_override=cache_salt)
            lat["si_wo_streaming"]   = si_wo_streaming
            lat["si_retrieve_ms"]    = si_diag["retrieve_ms"]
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
                dp_real_prefix=dp_real_prefix, no_q_reprefill=no_q_reprefill,
                eos_event=eos_event, eos_state=eos_state)

        all_ids = d_ids + dp_ids
        result.update({
            "method": "skippad",
            "d_doc_ids": d_ids, "dp_doc_ids": dp_ids,
            "answer": text,
            "recall_d":    recall_ids(d_ids, gold_doc_ids),
            "recall_d_dp": recall_ids(all_ids, gold_doc_ids),
            "em":     exact_match(text, gold_answer),
            "tok_f1": token_f1(text, gold_answer),
            # --- utilization study: prefill D only (small); D' retrieved DURING decode ---
            "util_embed_ms":     _os_embed_ms,
            "util_dretrieve_ms": _os_dretrieve_ms,               # CPU, critical path
            "util_prefill_ms":   lat.get("ttft_ms", 0.0),        # GPU, D only (small)
            "util_decode_ms":    lat.get("decode_ms", 0.0),      # GPU
            "util_overlap_ms":   lat.get("si_retrieve_ms", 0.0), # D' search (overlaps decode, active compute)
            "util_overlap_span_ms": (((si_diag.get("last_step_wall") or 0.0)
                                      - (si_diag.get("first_step_wall") or 0.0)) * 1000.0),
            **{f"sp_{k}": v for k, v in lat.items()},
        })
        # Remember THIS round's OWN retrieval (D + fresh D') as next round's stale set.
        # Use _own_d (pre-prefill D) so C2's prefilled stale docs don't accumulate across rounds.
        if ours_stale_inject and ours_prev_docs is not None and conv_id is not None:
            ours_prev_docs[conv_id] = _own_d + collected_dp_docs
            result["sp_n_stale_injected"] = len(stale_docs)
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
    prefix = {"baseline": "base", "static_seq": "static", "skippad": "sp",
              "piperag": "pp"}.get(method, method)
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
    print(f"\n=== MT-RAG [{method}] ({len(valid)}/{len(results)} valid) ===")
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
    parser.add_argument("--index",        default=DEFAULT_INDEX)
    parser.add_argument("--doc-ids",      default=DEFAULT_DOC_IDS)
    parser.add_argument("--texts",        default=DEFAULT_TEXTS)
    parser.add_argument("--tasks",        default=MTRAG_GEN_TASKS)
    parser.add_argument("--method",       default="skippad",
                        choices=["baseline", "static_seq", "skippad", "piperag"])
    parser.add_argument("--domain",       default=None,
                        help="Filter by domain (clapnq/cloud/fiqa/govt)")
    parser.add_argument("--top-k",        type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--top-k-dp",     type=int, default=DEFAULT_TOP_KDP)
    parser.add_argument("--nprobe-low",   type=int, default=4)
    parser.add_argument("--nprobe-high",  type=int, default=64)
    parser.add_argument("--max-examples", type=int, default=500)
    parser.add_argument("--warmup",       type=int, default=0,
                        help="Tag first N records is_warmup=True so analysis can drop them")
    parser.add_argument("--output",       default=None)
    parser.add_argument("--gpu",          default="0")
    parser.add_argument("--model",        default=None)
    parser.add_argument("--max-model-len",type=int, default=4096)
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--no-chat-template", action="store_true",
                        help="Use raw prompt (no chat template, no system prompt)")
    parser.add_argument("--dp-real-prefix", action="store_true",
                        help="D' prefill uses real D tokens as prefix")
    parser.add_argument("--no-q-reprefill", action="store_true",
                        help="Disable Q reprefill after D' injection")
    parser.add_argument("--lsh-path", default=None,
                        help="Optional LSH index pickle path. Reinterprets nprobe-low/high as n_tables_low/high.")
    parser.add_argument("--annoy-path", default=None,
                        help="Optional Annoy index path. Reinterprets nprobe-low/high as search_k.")
    parser.add_argument("--annoy-metric", default="dot")
    parser.add_argument("--use-flat", action="store_true",
                        help="Pure brute-force scan. Reinterprets nprobe-low/high as scan budget.")
    parser.add_argument("--multi-turn", action="store_true",
                        help="Multi-turn mode: prompt includes full conversation history, "
                             "examples sorted by (conv_id, turn), cache_salt=conv_id so "
                             "same-conv turns share vLLM prefix cache. Without this flag, "
                             "only the last user turn is used (legacy single-round mode).")
    args = parser.parse_args()

    if args.no_chat_template:
        eval_common.USE_CHAT_TEMPLATE = False

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)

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
        if os.environ.get("SKIPPAD_ANNOY_WALK") == "1":
            from annoy_walk import AnnoyTreeWalker
            _d = index.d if hasattr(index, "d") else 1024
            index._annoy_walker = AnnoyTreeWalker(args.annoy_path, _d,
                                                  annoy_idx.get_n_items(), annoy_idx.get_n_trees())
            print(f"  [SKIPPAD_ANNOY_WALK=1] eager resumable Annoy walk enabled (fair vs baseline/static)")

    if args.use_flat:
        from hnsw_streaming import build_hnsw_views
        if not hasattr(index, "_hnsw_views"):
            index._hnsw_views = build_hnsw_views(index)
        print(f"  Flat (brute-force) mode: {index._hnsw_views['ntotal']:,} vectors per query")
        index._use_flat = True

    print("Loading doc_ids...")
    with open(args.doc_ids) as f:
        row_to_docid = [line.strip() for line in f]

    print(f"Loading text map: {args.texts}")
    text_map = load_text_map(args.texts)
    print(f"  {len(text_map)} docs loaded")

    print(f"Loading encoder: {EMBED_MODEL}")
    encoder = SentenceTransformer(EMBED_MODEL)

    model_path = args.model or MODEL_PATH
    print(f"Starting vLLM engine: {model_path.rstrip('/').split('/')[-1]}")
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.engine.arg_utils import AsyncEngineArgs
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

    print(f"Loading MT-RAG generation tasks: {args.tasks}")
    with open(args.tasks) as f:
        all_tasks = [json.loads(l) for l in f if l.strip()]

    # Filter: ANSWERABLE only, optionally by domain
    examples = [t for t in all_tasks
                if 'ANSWERABLE' in t.get('Answerability', [''])[0]
                and 'UN' not in t.get('Answerability', [''])[0]]
    if args.domain:
        examples = [t for t in examples
                    if args.domain.lower() in t.get('Collection', '').lower()]
    # Multi-turn mode: sort by (conversation_id, turn) so consecutive examples
    # share a growing prefix → cross-turn vLLM prefix cache hits work.
    # Without sorting, examples from different convs interleave and prefix
    # cache benefit is lost.
    if args.multi_turn:
        examples = sorted(examples,
                          key=lambda t: (t.get("conversation_id", ""),
                                         t.get("turn", 0)))
    examples = examples[:args.max_examples]
    print(f"  {len(examples)} ANSWERABLE tasks  method={args.method}  "
          f"top_k={args.top_k}  top_k_dp={args.top_k_dp}  "
          f"multi_turn={args.multi_turn}")
    print(f"  nprobe_low={args.nprobe_low}  nprobe_high={args.nprobe_high}")

    out_path = (args.output or
                f"results/mtrag_stream/{args.method}"
                f"_np{args.nprobe_low}_{args.nprobe_high}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    from compactds_retrieval import read_dynamic_k_env
    dynamic_k_cfg = read_dynamic_k_env()
    if dynamic_k_cfg is not None:
        print(f"  Dynamic-K enabled: {dynamic_k_cfg}")

    from eval_common import ResumableJSONL
    saver = ResumableJSONL(out_path)
    if saver.skip_count > 0:
        print(f"  Resume: {saver.skip_count} examples already done in {out_path}, "
              f"skipping to idx={saver.skip_count}")

    async def run_all():
        piperag_deferred = {}   # conv_id -> previous-turn D' (stale), for method=piperag
        ours_prev_docs = {}     # conv_id -> previous-round docs, for ours multiround stale-inject
        for i, ex in enumerate(tqdm(examples, desc=args.method)):
            if saver.should_skip(i):
                continue
            input_msgs = ex.get("input", [])
            # Multi-turn build: history = all messages before the final user turn
            # question = text of the final user turn
            # Single-turn fallback: history=None, question = last user turn text
            # (legacy behavior — discards prior history)
            if args.multi_turn and input_msgs:
                # Find last user turn
                last_user_idx = None
                for j, m in enumerate(input_msgs):
                    if m["speaker"] == "user":
                        last_user_idx = j
                if last_user_idx is None:
                    continue
                question = input_msgs[last_user_idx]["text"]
                # Map MTRAG speakers → chat-template roles
                _role_map = {"user": "user", "agent": "assistant"}
                history = [{"role": _role_map[m["speaker"]],
                            "content": m["text"]}
                           for m in input_msgs[:last_user_idx]
                           if m["speaker"] in _role_map]
                # cache_salt strategy via SKIPPAD_MT_SALT_MODE env var:
                #   conv  — use conv_id; same salt across all turns of same
                #           conv → cross-turn cache hits. WARNING: Branch ④
                #           shadow pipeline hangs on this (vLLM bug).
                #   notoken/none — None → vLLM uses pure token-based hash
                #           (cross-turn hits still possible via matching
                #           token prefix). Safe for Branch ④.
                #   uniq  — let _stable_cache_salt(docs,query) compute a
                #           per-turn unique salt. No cross-turn hits.
                _salt_mode = os.environ.get("SKIPPAD_MT_SALT_MODE", "notoken")
                if _salt_mode == "conv":
                    cache_salt = ex.get("conversation_id")
                elif _salt_mode == "uniq":
                    cache_salt = "uniq-" + str(uuid.uuid4())
                else:  # "notoken" / "none" — let vLLM hash on tokens alone
                    cache_salt = None
            else:
                user_turns = [m for m in input_msgs if m["speaker"] == "user"]
                question = user_turns[-1]["text"] if user_turns else ""
                history = None
                cache_salt = None
            gold_answer = ex["targets"][0]["text"] if ex.get("targets") else ""
            gold_set = [t.get("text", "") for t in ex.get("targets", []) if t.get("text")] or [gold_answer]
            gold_doc_ids = [c["document_id"] for c in ex.get("contexts", [])
                            if c.get("reference") is True]

            if not question or not gold_answer:
                continue

            try:
                r = await eval_example(
                    i, question, gold_answer, gold_doc_ids,
                    engine, tokenizer, index, row_to_docid, text_map, encoder,
                    method=args.method, top_k=args.top_k, top_k_dp=args.top_k_dp,
                    nprobe_low=args.nprobe_low, nprobe_high=args.nprobe_high,
                    dp_real_prefix=args.dp_real_prefix,
                    no_q_reprefill=args.no_q_reprefill,
                    dynamic_k_cfg=dynamic_k_cfg,
                    history=history,
                    cache_salt=cache_salt,
                    conv_id=ex.get("conversation_id", ""),
                    piperag_deferred=piperag_deferred,
                    ours_prev_docs=ours_prev_docs,
                )
                # Tag the result with conv/turn metadata for analysis
                if args.multi_turn:
                    r["conv_id"]  = ex.get("conversation_id", "")
                    r["turn_idx"] = ex.get("turn", 0)
                    r["hist_len"] = len(history) if history else 0
                # EM aligned with NQ/TriviaQA: substring-match against ANY acceptable target.
                if r.get("answer"):
                    r["em"] = em_against_any(r["answer"], gold_set)
                    r["gold_answers_all"] = gold_set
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
                    f1  = mean([x.get("tok_f1")      for x in valid])
                    rd  = mean([x.get("recall_d")    for x in valid])
                    rdp = mean([x.get("recall_d_dp") for x in valid])
                    tqdm.write(f"  [{i+1}] F1={f1:.3f} "
                               f"Recall@D={rd:.3f} Recall@D+D'={rdp:.3f}")

    asyncio.get_event_loop().run_until_complete(run_all())
    results = saver.finalize()
    print(f"\nSaved {len(results)} results → {out_path}")
    print_summary(results, args.method)


if __name__ == "__main__":
    main()
