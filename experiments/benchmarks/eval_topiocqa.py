"""
TopiOCQA streaming evaluation (multi-turn conversational QA over Wikipedia).

Cloned from eval_mtrag_stream.py — same baseline / static_seq / skippad pipeline.

Dataset: data/topiocqa/topiocqa_valid.jsonl (2514 turn records, 205 conversations).
  Per-record:
    Conversation_no, Turn_no
    Question (current user turn)
    Answer (gold short answer); Additional_answers (alt golds)
    Context: flat list [Q1, A1, Q2, A2, ...] of prior turn history
    Topic, Gold_passage

Wikipedia retrieval via data/faiss_wiki/index.ivf (same as ASQA/NQ/HotpotQA).

Paper usage (the first 1000 dev turns, NQ-open's configuration K=1, K'=2, nprobe 4/64):
  - Experiment 1 (across LLMs): methods baseline / static_seq / ours via runners/run_exp.py
    (benchmark `topiocqa` in configs/benchmarks.yaml).
  - Experiment 6 (multi-round QA, vs. PipeRAG): methods ours / piperag / piperag_slip with
    SKIPPAD_INJECTION_AWARE_APC=0 (see experiments/studies/piperag/run_topiocqa_table8.sh).
  Both set SKIPPAD_CONV_RETRIEVAL=1: the retrieval query is the last 4 history messages plus the
  question, for every method.

Usage:
  SKIPPAD_CONV_RETRIEVAL=1 python experiments/benchmarks/eval_topiocqa.py --method skippad \\
    --multi-turn --nprobe-low 4 --nprobe-high 64 --top-k 1 --top-k-dp 2 \\
    --max-examples 1000 --max-model-len 8192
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
)
from eval_short_qa_common import em_against_any   # EM aligned w/ NQ/TriviaQA (match ANY gold)
from eval_short_qa_common import make_cot_split_fn, extract_cot_answer, f1_against_best
from eval_common import (
    run_baseline, run_masked_pad, run_static_rag,
)

# ── Config ─────────────────────────────────────────────────────────────────────

DEFAULT_TOP_K   = 3    # D docs
DEFAULT_TOP_KDP = 2    # D' docs to inject
MAX_D_PRIME     = int(os.environ.get("SKIPPAD_MAX_D_PRIME", 64))   # PAD blocks reserved
MAX_TOKENS      = 200
STOP_STRINGS    = ["!!!!"]
# --cot: NQ/TriviaQA-style CoT prompt ("reason briefly, then 'Answer: X'"), conversation history
# kept; EM / tok-F1 are scored on the extracted final answer. Set from the CLI in main().
COT             = False
# Generation cap under --cot. With 200, llama-8b's multi-turn reasoning hit the cap before the
# "Answer:" line on 30-42% of turns (qwen-32b ~0%), so --cot raises it.
COT_MAX_TOKENS  = 400

TOPIOCQA_VALID  = "data/topiocqa/topiocqa_valid.jsonl"
DEFAULT_INDEX   = "data/faiss_wiki/index.ivf"
DEFAULT_DOC_IDS = "data/faiss_wiki/doc_ids.txt"
DEFAULT_TEXTS   = "data/faiss_wiki/texts.jsonl"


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
    if COT:
        _split_fn = make_cot_split_fn(history or None)
    elif history:
        from eval_common import _split_rag_prompt_with_history
        def _split_with_history(tokenizer, docs, query):
            return _split_rag_prompt_with_history(tokenizer, docs, query, history)
        _split_fn = _split_with_history
    else:
        _split_fn = None
    t_user = time.perf_counter()
    result = {"idx": idx, "question": question, "gold_answer": gold_answer}

    # Conversational retrieval (SKIPPAD_CONV_RETRIEVAL=1): TopiOCQA questions are
    # NON-STANDALONE ("what is this film about?") — retrieving on the raw question
    # fails (it inherently needs history, like the paper's T5-rewriter/conv-DPR).
    # Prepend recent history to the RETRIEVAL query; generation still uses the
    # original question + history. Switchable, default OFF (=old raw-query behavior).
    rquery = question
    if os.environ.get("SKIPPAD_CONV_RETRIEVAL") == "1" and history:
        _win = int(os.environ.get("SKIPPAD_CONV_RETRIEVAL_WIN", "4"))
        _ht = " ".join(h.get("content", "") for h in history[-_win:])
        rquery = (_ht + " " + question).strip()

    if method == "baseline":
        docs_d = await asyncio.to_thread(
            retrieve_faiss, index, row_to_docid, text_map, encoder,
            rquery, top_k, nprobe_low)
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
            **{f"base_{k}": v for k, v in lat.items()},
        })

    elif method == "static_seq":
        docs_all = await asyncio.to_thread(
            retrieve_faiss, index, row_to_docid, text_map, encoder,
            rquery, top_k + top_k_dp, nprobe_high)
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
            **{f"static_{k}": v for k, v in lat.items()},
        })

    elif method == "piperag":
        # PipeRAG conceptual baseline (multi-round): pipeline + STALE prefetch, no inject.
        # Turn N = fresh D_N (current rquery) + STALE D'_{N-1} (prefetched at turn N-1 with
        # turn N-1's rquery) prefilled together; D'_N prefetched off-path for N+1. On
        # TopiOCQA's topic DRIFT the stale D' is the PREVIOUS subtopic's docs → wrong for
        # turn N. vs ours: ours injects FRESH D' (current rquery) → right docs on drift.
        deferred = (piperag_deferred.get(conv_id, [])
                    if (piperag_deferred is not None and conv_id is not None) else [])
        docs_d = await asyncio.to_thread(
            retrieve_faiss, index, row_to_docid, text_map, encoder,
            rquery, top_k, nprobe_low)
        if not docs_d:
            return {**result, "skipped": True}
        d_id_set = set(d["doc_id"] for d in docs_d)
        dp_stale = [d for d in deferred if d["doc_id"] not in d_id_set][:top_k_dp]
        docs_all = docs_d + dp_stale
        # PipeRAG design: prefetch D' for the NEXT turn CONCURRENTLY with THIS turn's
        # generation (query = this turn's rquery, off the TTFT critical path, stale for N+1).
        # Launched as an asyncio task BEFORE run_static_rag so the CPU faiss search overlaps
        # the GPU decode -- same as eval_mtrag_stream.py (the Table 8 MTRAG runs).
        prefetch_task = None
        if piperag_deferred is not None and conv_id is not None and top_k_dp > 0:
            prefetch_task = asyncio.create_task(asyncio.to_thread(
                retrieve_faiss, index, row_to_docid, text_map, encoder,
                rquery, top_k + top_k_dp, nprobe_high))
        text, lat = await run_static_rag(engine, tokenizer, docs_all, question,
                                         t_user, max_tokens=MAX_TOKENS, stop=STOP_STRINGS,
                                         split_fn=_split_fn,
                                         cache_salt_override=cache_salt)
        if prefetch_task is not None:
            docs_next = await prefetch_task
            piperag_deferred[conv_id] = docs_next[top_k:top_k + top_k_dp]
        d_ids = [d["doc_id"] for d in docs_d]
        dp_ids = [d["doc_id"] for d in dp_stale]
        all_ids = d_ids + dp_ids
        result.update({
            "method": "piperag",
            "d_doc_ids": d_ids, "dp_doc_ids": dp_ids,
            "answer": text,
            "recall_d":    recall_ids(d_ids, gold_doc_ids),
            "recall_d_dp": recall_ids(all_ids, gold_doc_ids),
            "em":     exact_match(text, gold_answer),
            "tok_f1": token_f1(text, gold_answer),
            "pp_n_deferred": len(dp_stale),
            **{f"pp_{k}": v for k, v in lat.items()},
        })

    elif method == "skippad":
        from ivf_retrieval import read_k_adaptive_env, apply_kadapt_truncation
        kadapt_cfg = read_k_adaptive_env()

        # Ablation: SKIPPAD_PREFETCH_DP=1 — sync-prefetch full D' BEFORE t_user.
        prefetched_dp_full = None
        if os.getenv("SKIPPAD_PREFETCH_DP", "0") == "1":
            prefetched_dp_full = await asyncio.to_thread(
                retrieve_faiss, index, row_to_docid, text_map, encoder,
                rquery, top_k + top_k_dp, nprobe_high)
            t_user = time.perf_counter()

        state = await asyncio.to_thread(
            streaming_retrieve_init, index, encoder, rquery)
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

        # Multi-round stale docs + C2 -- ported verbatim from eval_mtrag_stream.py (the
        # Table 8 MTRAG runs). Both switches default OFF, so plain `ours` is unchanged.
        # SKIPPAD_MULTIROUND_STALE_INJECT=1: carry the previous round's own docs (D + fresh
        # D') into this round, highest score first, excluding docs already in this round's D.
        ours_stale_inject = bool(int(os.environ.get("SKIPPAD_MULTIROUND_STALE_INJECT", "0")))
        stale_chunk_sz = max(1, int(os.environ.get("SKIPPAD_STALE_CHUNK_SIZE", "2")))
        stale_docs = []
        if ours_stale_inject and ours_prev_docs is not None and conv_id is not None:
            _seen0 = set(d_ids)
            stale_docs = sorted(
                [d for d in ours_prev_docs.get(conv_id, []) if d.get("doc_id") not in _seen0],
                key=lambda d: -d.get("score", 0.0))
        # C2 (SKIPPAD_STALE_PREFILL=1): PREFILL exactly top_k_dp stale docs (= PipeRAG's
        # stale-D' budget) and inject ONLY this round's fresh D', so injection is a clean
        # additive contribution on top of a PipeRAG-style base. `_own_d` keeps THIS round's
        # own D for the next-round carry, so prefilled stale docs do not accumulate.
        _own_d = docs_d
        if stale_docs and bool(int(os.environ.get("SKIPPAD_STALE_PREFILL", "0"))):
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

            _base_gen = docs_chunk_gen()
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
            **{f"sp_{k}": v for k, v in lat.items()},
        })
        # Remember THIS round's OWN retrieval (D + fresh D') as next round's stale set.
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
    parser.add_argument("--tasks",        default=TOPIOCQA_VALID)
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
    parser.add_argument("--cot", action="store_true",
                        help="CoT prompt as for NQ/TriviaQA (history kept); EM / tok-F1 are "
                             "scored on the extracted final answer (extracted_answer); "
                             "generation cap COT_MAX_TOKENS.")
    args = parser.parse_args()
    global COT, MAX_TOKENS
    COT = args.cot
    if COT:
        MAX_TOKENS = COT_MAX_TOKENS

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
        gpu_memory_utilization=float(os.environ.get("SKIPPAD_GPU_MEM_UTIL", "0.85")),  # 0.85 unless overridden (e.g. 123B on 2 GPUs)
        max_model_len=args.max_model_len,
        enable_prefix_caching=(
            bool(int(os.environ.get("SKIPPAD_PREFIX_CACHE_FIX", "0")))
            or bool(int(os.environ.get("SKIPPAD_INJECTION_AWARE_APC", "0")))),
    ))
    tokenizer = asyncio.get_event_loop().run_until_complete(engine.get_tokenizer())

    print(f"Loading TopiOCQA tasks: {args.tasks}")
    with open(args.tasks) as f:
        all_tasks = [json.loads(l) for l in f if l.strip()]

    examples = list(all_tasks)
    # Multi-turn: sort by (Conversation_no, Turn_no) so consecutive examples
    # share growing prefix → cross-turn vLLM prefix cache hits.
    if args.multi_turn:
        examples = sorted(examples,
                          key=lambda t: (int(t.get("Conversation_no", 0)),
                                         int(t.get("Turn_no", 0))))
    examples = examples[:args.max_examples]
    print(f"  {len(examples)} turn records  method={args.method}  "
          f"top_k={args.top_k}  top_k_dp={args.top_k_dp}  "
          f"multi_turn={args.multi_turn}")
    print(f"  nprobe_low={args.nprobe_low}  nprobe_high={args.nprobe_high}")

    out_path = (args.output or
                f"results/topiocqa/{args.method}"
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
        piperag_deferred = {}   # conv_id -> previous-turn D' (stale), for method=piperag
        ours_prev_docs = {}     # conv_id -> previous-round docs, for C2 / multiround stale-inject
        for i, ex in enumerate(tqdm(examples, desc=args.method)):
            if saver.should_skip(i):
                continue
            question = ex.get("Question", "")
            # Gold: primary Answer + Additional_answers (skip UNANSWERABLE/ABSTAIN)
            gold_set = []
            if ex.get("Answer"):
                gold_set.append(ex["Answer"])
            for alt in ex.get("Additional_answers", []):
                a = alt.get("Answer", "") if isinstance(alt, dict) else ""
                if a and a not in {"UNANSWERABLE", "ABSTAIN"}:
                    gold_set.append(a)
            # Use the primary Answer for em/f1 (others as alternatives)
            gold_answer = ex.get("Answer", "")

            # Multi-turn build: Context = flat [Q1, A1, Q2, A2, ...]
            if args.multi_turn:
                ctx = ex.get("Context", []) or []
                # Each item is a string; alternates user/assistant
                history = []
                for j, txt in enumerate(ctx):
                    role = "user" if j % 2 == 0 else "assistant"
                    history.append({"role": role, "content": str(txt)})
                _salt_mode = os.environ.get("SKIPPAD_MT_SALT_MODE", "notoken")
                if _salt_mode == "conv":
                    cache_salt = str(ex.get("Conversation_no", ""))
                elif _salt_mode == "uniq":
                    cache_salt = "uniq-" + str(uuid.uuid4())
                else:
                    cache_salt = None
            else:
                history = None
                cache_salt = None
            # TopiOCQA has a Gold_passage (with id, title, text); use as
            # single-element gold doc list for recall computation.
            gp = ex.get("Gold_passage", {}) or {}
            gold_doc_ids = [str(gp.get("id"))] if gp.get("id") else []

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
                    conv_id=str(ex.get("Conversation_no", "")),
                    piperag_deferred=piperag_deferred,
                    ours_prev_docs=ours_prev_docs,
                )
                # Tag with TopiOCQA conv/turn metadata
                if args.multi_turn:
                    r["conv_id"]  = ex.get("Conversation_no", 0)
                    r["turn_idx"] = ex.get("Turn_no", 0)
                    r["hist_len"] = len(history) if history else 0
                    r["topic"]    = ex.get("Topic", "")
                # Also record the alt-answer list for richer eval downstream
                r["gold_answers_all"] = gold_set
                # EM aligned with NQ/TriviaQA: substring-match against ANY acceptable answer.
                # --cot: score the extracted final answer, not the reasoning (as NQ/TriviaQA do).
                if r.get("answer") and args.cot:
                    r["extracted_answer"] = extract_cot_answer(r["answer"])
                    r["em"] = em_against_any(r["extracted_answer"], gold_set)
                    r["tok_f1"] = f1_against_best(r["extracted_answer"], gold_set)
                elif r.get("answer"):
                    r["em"] = em_against_any(r["answer"], gold_set)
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
