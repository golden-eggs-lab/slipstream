"""IVF / FAISS retrieval + streaming helpers — Slipstream's shared retrieval layer.

Used by every Standard-RAG benchmark driver. Provides:
  - retrieve_faiss(): one-shot IVF search (used by the baseline / static_seq methods)
  - streaming_retrieve_init/advance/top/step(): the resumable, incremental-nprobe IVF
    search that backs Slipstream's streaming retrieval (paper Section 4.1)
  - streaming_retrieve_step_dynamic() + read_dynamic_k_env() / read_k_adaptive_env()
    + apply_kadapt_truncation(): the dynamic-K / K-adaptive streaming stepping

The streaming helpers take an `index`, an `encoder`, and a `row_resolver` callable
(row_id -> {"doc_id", "text"}), keeping them generic across the IVF-Flat wiki / MTRAG
indices and any shard-based mapping.

(Module formerly named compactds_retrieval; the CompactDS-specific datastore loaders
have been removed — they were used only by the reasoning-benchmark drivers that are
not part of this release.)
"""
from __future__ import annotations

import os
from typing import Optional

import faiss
import numpy as np


def retrieve_faiss(index, row_resolver, encoder, query: str,
                   top_k: int, nprobe: int,
                   exclude_ids: Optional[list[str]] = None) -> list[dict]:
    """One-shot FAISS search. Used by baseline (nprobe_low) and
    static_seq (nprobe_high). Returns list of {"doc_id","text","score"}.
    """
    emb = encoder.encode([query], normalize_embeddings=True).astype(np.float32)
    index.nprobe = nprobe
    fetch_k = top_k + len(exclude_ids or []) + 5
    scores, indices = index.search(emb, fetch_k)
    exclude_set = set(exclude_ids or [])
    docs: list[dict] = []
    seen_ids = set()
    for score, row_id in zip(scores[0], indices[0]):
        if row_id < 0:
            continue
        rec = row_resolver(int(row_id))
        did = rec["doc_id"]
        if did in exclude_set or did in seen_ids:
            continue
        seen_ids.add(did)
        docs.append({"doc_id": did, "text": rec["text"], "score": float(score)})
        if len(docs) == top_k:
            break
    return docs


def streaming_retrieve_init(index, encoder, query: str,
                             nprobe_max: int = None) -> dict:
    """Precompute centroid distances. By default scans all nlist centroids
    (backwards compat). With `nprobe_max` hint, only ranks the top
    `2 * nprobe_max` centroids — much cheaper on large nlist (CompactDS
    nlist=65536: 14.6ms full vs 7.5ms at k=128).

    The pool size is 2x the expected max nprobe to give buffer for
    streaming_advance lazy extension if needed.
    """
    emb = encoder.encode([query], normalize_embeddings=True).astype(np.float32)
    quantizer = faiss.downcast_index(index.quantizer)
    # SKIPPAD_DISABLE_LAZY_INIT=1 forces full nlist scan (pre-lazy behavior)
    # for ablation; useful to verify lazy init is truly retrieval-bit-identical.
    if nprobe_max is None or os.getenv("SKIPPAD_DISABLE_LAZY_INIT", "0") == "1":
        target = index.nlist
    else:
        target = min(index.nlist, max(2 * nprobe_max, 32))
    all_dists, all_centroid_ids = quantizer.search(emb, target)
    return {
        "emb": emb,
        "all_dists": all_dists,
        "all_centroid_ids": all_centroid_ids,
        "best": [],          # list of (score, row_id) sorted descending by score
        "last_nprobe": 0,
        "nlist": index.nlist,
        "centroid_pool_size": target,
    }


def streaming_advance(index, state: dict, nprobe: int, top_k_hint: int = 8) -> None:
    """Advance the streaming retrieval state to scan up to `nprobe` clusters.
    Idempotent: if state already at >= nprobe, no-op. Mutates state in place.

    `top_k_hint` is used to size the FAISS over-sample fetch_k. Set this to
    your largest expected eventual extraction (K_max + Kp_max) so the
    accumulator pool is large enough for any subsequent streaming_top() call.

    Conceptually: the retrieval state is ONE continuous accumulator of
    (score, row_id) pairs across all scan windows; this function just feeds
    more candidates into it as more clusters are explored.
    """
    nprobe = min(nprobe, state["nlist"])
    if nprobe <= state["last_nprobe"]:
        return
    # Lazy extend centroid pool if requested nprobe exceeds what was scanned at init
    pool_sz = state.get("centroid_pool_size", state["all_centroid_ids"].shape[1])
    if nprobe > pool_sz:
        quantizer = faiss.downcast_index(index.quantizer)
        target = min(state["nlist"], max(2 * nprobe, pool_sz * 2))
        all_dists, all_centroid_ids = quantizer.search(state["emb"], target)
        state["all_dists"] = all_dists
        state["all_centroid_ids"] = all_centroid_ids
        state["centroid_pool_size"] = target
    new_slice = slice(state["last_nprobe"], nprobe)
    new_cids = state["all_centroid_ids"][:, new_slice].copy()
    new_dists = state["all_dists"][:, new_slice].copy()
    n_new = nprobe - state["last_nprobe"]
    index.nprobe = n_new
    # Over-sample so the state pool retains enough rank K+1..N candidates
    # from each scan window to compete with future windows.
    # SKIPPAD_DISABLE_OVERSAMPLE=1 reverts to pre-fix behavior for ablation.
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
    # Dedupe by row_id keeping max score, then sort
    dedupe: dict[int, float] = {}
    for s, r in state["best"]:
        if r not in dedupe or s > dedupe[r]:
            dedupe[r] = s
    state["best"] = sorted(
        ((s, r) for r, s in dedupe.items()), key=lambda x: -x[0])[:pool_cap]
    state["last_nprobe"] = nprobe


def streaming_top(state: dict, top_k: int, row_resolver,
                  exclude_ids: Optional[list[str]] = None) -> list[dict]:
    """Extract top-k docs from the current streaming state pool.
    No FAISS work; pure slicing + dedup-by-doc-id.

    Returns docs as {"doc_id","text","score"} sorted by score desc, with
    `exclude_ids` filtered out. Caller is responsible for ensuring the
    state has been advanced (via streaming_advance) to a sufficient
    nprobe to contain the desired top-k.
    """
    exclude_set = set(exclude_ids or [])
    out: list[dict] = []
    seen_doc_ids = set()
    for score, row_id in state["best"]:
        rec = row_resolver(row_id)
        did = rec["doc_id"]
        if did in exclude_set or did in seen_doc_ids:
            continue
        seen_doc_ids.add(did)
        out.append({"doc_id": did, "text": rec["text"], "score": float(score)})
        if len(out) == top_k:
            break
    return out


def streaming_retrieve_step(index, row_resolver, state: dict,
                             nprobe: int, top_k: int,
                             exclude_ids: Optional[list[str]] = None) -> list[dict]:
    """Backwards-compat wrapper: advance + top in one call.

    Equivalent to:
        streaming_advance(index, state, nprobe, top_k_hint=top_k)
        return streaming_top(state, top_k, row_resolver, exclude_ids)

    New code should prefer the explicit two-step form for clarity.
    """
    streaming_advance(index, state, nprobe, top_k_hint=top_k)
    return streaming_top(state, top_k, row_resolver, exclude_ids)


# ─────────────────────────────────────────────────────────────────────────────
# Dynamic-K early-stop wrapper (Track 2)
# ─────────────────────────────────────────────────────────────────────────────

def streaming_retrieve_step_dynamic(step_fn, state: dict,
                                     nprobe_high: int, top_k: int,
                                     *, stable_window: int = 3, step: int = 4,
                                     deadline_ms: float = 0.0
                                     ) -> tuple[list[dict], dict]:
    """Walk nprobe in increments of `step` from state["last_nprobe"] up to
    nprobe_high. Stop early when:
      - top-K doc_id set has not changed for `stable_window` consecutive
        increments (Dynamic-K #2: stability stopping), or
      - elapsed wall-clock time >= deadline_ms (Dynamic-K #1: deadline-aware,
        only active when deadline_ms > 0), or
      - nprobe_high reached.

    `step_fn(state, nprobe, top_k) -> list[dict]` is a caller-provided
    closure that wraps the appropriate `streaming_retrieve_step` (CompactDS
    `row_resolver` style or wiki/mtrag `(row_to_docid, text_map)` style).

    Returns (docs, diag) where diag = {
        "stop_reason": "stable" | "deadline" | "max_nprobe",
        "final_nprobe": int,
        "elapsed_ms": float,
        "n_steps": int,
    }.

    M=3 step=4 = 12-cluster lookahead is the safe default for stability —
    score-gap stopping is brittle on cosine-normalized scores; doc_id set
    membership is the only thing that affects downstream KV.
    """
    import time as _time
    t0 = _time.perf_counter()
    history: list[frozenset] = []
    docs: list[dict] = []
    cur = state["last_nprobe"]
    n_steps = 0
    stop_reason = "max_nprobe"

    while cur < nprobe_high:
        cur = min(cur + step, nprobe_high)
        docs = step_fn(state, cur, top_k)
        n_steps += 1

        if deadline_ms > 0:
            elapsed = (_time.perf_counter() - t0) * 1000.0
            if elapsed >= deadline_ms:
                stop_reason = "deadline"
                break

        topk_set = frozenset(d["doc_id"] for d in docs)
        history.append(topk_set)
        if len(history) > stable_window + 1:
            history = history[-(stable_window + 1):]
        if len(history) >= stable_window + 1:
            if all(h == history[-1] for h in history):
                stop_reason = "stable"
                break

    elapsed_ms = (_time.perf_counter() - t0) * 1000.0
    return docs, {
        "stop_reason": stop_reason,
        "final_nprobe": cur,
        "elapsed_ms": elapsed_ms,
        "n_steps": n_steps,
    }


def read_dynamic_k_env() -> Optional[dict]:
    """Read SKIPPAD_DYNAMIC_K* env vars; return None if disabled.

    Vars:
      SKIPPAD_DYNAMIC_K=1            opt-in master switch (default off)
      SKIPPAD_DYNAMIC_K_WINDOW=3     M (consecutive stable steps)
      SKIPPAD_DYNAMIC_K_STEP=4       nprobe increment
      SKIPPAD_DYNAMIC_K_DEADLINE_MS=0  wall-clock cap (0 = disabled)
    """
    if os.getenv("SKIPPAD_DYNAMIC_K", "0") != "1":
        return None
    return {
        "stable_window": int(os.getenv("SKIPPAD_DYNAMIC_K_WINDOW", "3")),
        "step": int(os.getenv("SKIPPAD_DYNAMIC_K_STEP", "4")),
        "deadline_ms": float(os.getenv("SKIPPAD_DYNAMIC_K_DEADLINE_MS", "0")),
    }


# ─────────────────────────────────────────────────────────────────────────────
# K-adaptive: score-based truncation (Track 2 #4a)
# ─────────────────────────────────────────────────────────────────────────────

def apply_score_truncation(scores: list[float], theta: float,
                           k_min: int, k_max: int) -> int:
    """Ratio-mode: keep doc i iff scores[i] / scores[0] >= theta.

    Encoder-dependent because the score CDF differs between encoders
    (bge-large produces wider score spreads than contriever-msmarco).
    For an encoder-agnostic alternative see apply_score_truncation_elbow().
    """
    if not scores:
        return 0
    top1 = scores[0]
    if top1 <= 0:
        return min(k_min, len(scores))
    n = 1
    for i in range(1, min(k_max, len(scores))):
        if scores[i] / top1 >= theta:
            n += 1
        else:
            break
    return max(k_min, min(n, k_max, len(scores)))


def apply_score_truncation_elbow(scores: list[float],
                                  k_min: int, k_max: int,
                                  gap_factor: float = 2.0) -> int:
    """Elbow-mode: truncate at the LARGEST gap in the sorted score sequence
    (the "natural knee"), provided that gap exceeds `gap_factor * median_gap`.

    Encoder-agnostic because it looks at the SHAPE of the score curve, not
    absolute score ratios. The Pareto knee of quality-vs-K usually shows up
    as an outlier drop in the score sequence, independent of where the
    absolute scores live.

    Algorithm:
      1. Compute gaps[i] = scores[i] - scores[i+1] for i in [0, n_eff-1)
      2. Find argmax of gaps (the natural knee position)
      3. If max_gap > gap_factor * median_gap → truncate at that position
      4. Else (no clear knee, all gaps similar) → return k_max (keep all)
      5. Bound result to [k_min, k_max]

    Why argmax (not first-above-threshold): the BIGGEST gap is the most
    informative signal of the Pareto knee. Using "first above threshold"
    combined with k_min creates a pathology where the largest gap (often at
    position 0 = "top-1 dominates") is skipped because it's below k_min,
    forcing the algorithm to pick a weak secondary knee.

    Returns count of docs to keep (always in [k_min, k_max] ∩ [1, len]).
    """
    if not scores:
        return 0
    n_eff = min(len(scores), k_max)
    if n_eff <= k_min:
        return n_eff
    gaps = [scores[i] - scores[i+1] for i in range(n_eff - 1)]
    if not gaps:
        return n_eff
    sorted_gaps = sorted(gaps)
    median_gap = sorted_gaps[len(sorted_gaps) // 2]
    if median_gap <= 0:
        # Degenerate: scores tied or non-monotone — fall back to k_max
        return n_eff
    threshold = gap_factor * median_gap
    max_gap = max(gaps)
    if max_gap <= threshold:
        return n_eff  # no clear knee, keep full pool
    # argmax position; keep docs 0..i (inclusive) = i+1 docs
    elbow_pos = gaps.index(max_gap) + 1
    return max(k_min, min(elbow_pos, k_max))


def apply_kadapt_truncation(scores: list[float], cfg: dict,
                            k_min: int, k_max: int, side: str) -> int:
    """Dispatch based on cfg['mode'] = 'ratio' (default) or 'elbow'.
    `side` = 'k' or 'kp' so the caller's theta lookup is correct.
    """
    mode = cfg.get("mode", "ratio")
    if mode == "elbow":
        return apply_score_truncation_elbow(
            scores, k_min, k_max, gap_factor=cfg.get("gap_factor", 2.0))
    theta_key = f"{side}_theta"
    return apply_score_truncation(scores, cfg[theta_key], k_min, k_max)


def read_k_adaptive_env() -> Optional[dict]:
    """Read SKIPPAD_KADAPT_* env vars for K-adaptive truncation; None if off.

    Vars:
      SKIPPAD_KADAPT=1                 opt-in master switch
      SKIPPAD_KADAPT_MODE=ratio|elbow  truncation mode (default ratio)
      SKIPPAD_KADAPT_K_THETA=0.7       (ratio mode) theta for D side
      SKIPPAD_KADAPT_KP_THETA=0.6      (ratio mode) theta for D' side
      SKIPPAD_KADAPT_GAP_FACTOR=2.0    (elbow mode) gap > gap_factor*median triggers
      SKIPPAD_KADAPT_K_MIN=2           floor for K
      SKIPPAD_KADAPT_KP_MIN=0          floor for K' (0 = allow skip)

    K_max / Kp_max come from --top-k / --top-k-dp at eval level (treated
    as upper bounds when adaptive is on).
    """
    if os.getenv("SKIPPAD_KADAPT", "0") != "1":
        return None
    return {
        "mode":       os.getenv("SKIPPAD_KADAPT_MODE", "ratio"),
        "k_theta":    float(os.getenv("SKIPPAD_KADAPT_K_THETA",  "0.7")),
        "k_min":      int(os.getenv("SKIPPAD_KADAPT_K_MIN",      "2")),
        "kp_theta":   float(os.getenv("SKIPPAD_KADAPT_KP_THETA", "0.6")),
        "kp_min":     int(os.getenv("SKIPPAD_KADAPT_KP_MIN",     "0")),
        "gap_factor": float(os.getenv("SKIPPAD_KADAPT_GAP_FACTOR", "2.0")),
    }
