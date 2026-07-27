"""
Experiment 3 — HotpotQA + Chain-of-Thought: generation-as-query retrieval.

WHY HOTPOTQA-COT (vs the ASQA version in eval_piperag_genq.py)
----------------------------------------------------------
Exp3 (generation-as-query / RETRO / FLARE / PipeRAG-style: retrieve DURING a
single long generation, using the generated-so-far as the query) showed only a
TINY gen-as-query quality benefit on ASQA — ASQA's retrieval needs are fixed by
the question upfront, so re-querying with the generated text rarely surfaces a
NEW useful document. gen-as-query is supposed to shine on MULTI-HOP reasoning,
where the generated reasoning chain REVEALS the next entity to retrieve.

So we move to HotpotQA WITH a Chain-of-Thought prompt: the model writes a
step-by-step reasoning chain (the LONG generation), and each step's content
triggers a fresh retrieval. This is exactly the IRCoT / FLARE setting.

NOTE: Exp1's HotpotQA (eval_hotpot_stream.py) did NOT use CoT — it produced a
direct short answer. The CoT prompt is NEW here and is what makes the generation
long enough for gen-as-query to fire several times.

THREE METHODS (identical mechanism to eval_piperag_genq.py — just a CoT prompt +
HotpotQA data + EM/F1 metrics):

vanilla   Standard RAG. Retrieve once with the question (top_k, nprobe_high),
          generate the WHOLE CoT. No gen-as-query. Baseline.
          → eval_common.run_static_rag (with the CoT split_fn).

piperag   "Case 1" decoder-only emulation = CHUNKED RE-GENERATION (= FLARE):
          generate genq_interval tokens of CoT, take the generated-so-far
          (optionally prefixed with the question) as the query, retrieve
          top_k_dp NEW docs, RE-FORM the prompt with ALL accumulated docs
          PREPENDED, and continue. The generated-so-far is RE-PREFILLED each
          chunk (a stall per chunk). Repeat until stop / MAX_TOKENS.

ours      Single CONTINUOUS CoT generation via the streaming-inject machinery,
          but with GEN-AS-QUERY: a producer reads the generated-so-far (via
          gen_text_holder) and re-queries; retrieved docs are KV-INJECTED
          (lossless RoPE) into reserved PAD slots mid-generation — no re-prefill.

The gen-as-query PRODUCER (make_genq_producer / build_genq_query) and the
run_piperag re-prefill loop are bench-AGNOSTIC (they just generate text +
retrieve). The ONLY bench-specific parts are (a) the CoT prompt, (b) the data
loader, (c) the metrics + answer extraction. We IMPORT the producer + query
builder from eval_piperag_genq and COPY+ADAPT run_piperag / run_ours so the CoT
split_fn can be threaded through every method identically (fair comparison).

HotpotQA Metrics
----------------
EM           Exact match of the EXTRACTED final answer vs gold (normalized)
Token-F1     Token-level F1 of the extracted answer vs gold
Recall@D /
Recall@D+D'  gold supporting_facts titles found in retrieved set(s)

Both the raw CoT ("text") and the extracted short answer ("answer") are saved.

Usage
-----
python scripts/eval_piperag_hotpot.py \\
  --method ours --top-k 2 --top-k-dp 2 \\
  --nprobe-high 64 --type all \\
  --model /path/to/qwen --max-model-len 8192 --max-examples 200
"""
import argparse
import asyncio
import os
import time
import uuid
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
    EMBED_MODEL, MODEL_PATH, ResumableJSONL, mean,
    _split_rag_prompt, exact_match, token_f1,
    run_static_rag, run_masked_pad_streaming_inject,
)
# HotpotQA-consistent retrieval + recall + text loading (handles IVF / HNSW /
# LSH / Annoy / Flat). Same defaults as eval_hotpot_stream.py.
from eval_hotpot_stream import (
    load_text_map, retrieve_faiss, recall_ci,
)
# Bench-AGNOSTIC gen-as-query helpers — the query builder and the continuous
# producer are reused verbatim (they only generate text + retrieve). run_piperag
# and run_ours are COPIED below (not imported) so the CoT split_fn threads
# through every method.
from eval_piperag_genq import build_genq_query, make_genq_producer
# Robust CoT final-answer extractor (the "cot_extractor_v2" fix: uses the LAST
# "answer is"/"Answer:" match, not the first, so the CoT preamble does not steal
# the extraction). Reused from the NQ/TriviaQA short-QA helpers.
from eval_short_qa_common import extract_cot_answer, em_against_any

from vllm import SamplingParams


# ── Config ─────────────────────────────────────────────────────────────────────

DEFAULT_TOP_K   = 2    # D docs; HotpotQA has 2 gold docs per question
DEFAULT_TOP_KDP = 2    # NEW docs per gen-as-query round
MAX_D_PRIME     = int(os.environ.get("SKIPPAD_MAX_D_PRIME", 64))   # PAD blocks for D'
MAX_TOKENS      = 256   # room for a multi-step CoT so gen-as-query fires a few times
# CoT must not stop on "\n\n" (reasoning spans paragraphs); only on sentinels.
STOP_STRINGS    = ["!!!!", "????"]

# Generation-as-query knobs (env overridable; CLI flags override env below).
GENQ_INTERVAL         = int(os.environ.get("GENQ_INTERVAL", 48))
GENQ_QUERY_WINDOW     = int(os.environ.get("GENQ_QUERY_WINDOW", 200))   # trailing CHARS
GENQ_INCLUDE_QUESTION = bool(int(os.environ.get("GENQ_INCLUDE_QUESTION", 1)))
GENQ_MAX_QUERIES      = int(os.environ.get("GENQ_MAX_QUERIES", 8))


# ── CoT prompt (shared by vanilla / piperag / ours — fair) ──────────────────────

# A CoT cue is appended to the QUESTION portion of the [instruction][docs][question]
# prompt produced by eval_common._split_rag_prompt. It asks the model to reason
# step by step and then emit a final line of the form 'The answer is <answer>',
# which extract_cot_answer (cot_extractor_v2) reliably pulls out.
_COT_CUE = (
    " Let's think step by step, then give the final answer on its own line "
    'as: "The answer is <answer>".')


def make_hotpot_cot_split_fn():
    """Return a split_fn(tokenizer, docs, query) that appends the CoT cue to the
    question. Wraps eval_common._split_rag_prompt so the [instruction][docs]
    context (and chat template) is byte-identical to the other evals — only the
    question text gains the CoT instruction. Applied to ALL three methods so the
    comparison is fair."""
    def split_fn(tokenizer, docs, query):
        return _split_rag_prompt(tokenizer, docs, (query or "").rstrip() + _COT_CUE)
    return split_fn


# ── Bench loaders (HotpotQA / MuSiQue / Bamboogle) ──────────────────────────────
#
# Each loader returns a list of UNIFORM example dicts with the fields the rest of
# the pipeline needs, so the gen-as-query mechanism / CoT prompt / 3 methods /
# producer / timing / output schema stay bench-AGNOSTIC. Per-example fields:
#   question     : str   — the user question
#   gold_answer  : str   — the PRIMARY gold answer (stored verbatim in output)
#   golds        : list  — full gold list for substring EM (answer + aliases)
#   gold_titles  : list|None — wiki-index-aligned gold titles for recall, or None
#                              (None → recall_ci returns None, i.e. recall skipped)
#   type         : str   — question type / hop-count tag (drives the analysis)

def _load_hotpot(args):
    """HotpotQA fullwiki validation — UNCHANGED from the original loader."""
    if args.type not in ("all", "bridge", "comparison"):
        raise ValueError(
            f"--type {args.type!r} invalid for --bench hotpot "
            "(choose all|bridge|comparison)")
    ds = datasets.load_dataset("hotpot_qa", "fullwiki", split="validation")
    examples = list(ds)
    if args.type != "all":
        examples = [ex for ex in examples if ex["type"] == args.type]
    if args.stratified_sample and args.max_examples < len(examples):
        import random
        rng = random.Random(42)
        by_type: dict = {}
        for i, ex in enumerate(examples):
            by_type.setdefault(ex["type"], []).append(i)
        n = args.max_examples
        selected: list = []
        for t, indices in by_type.items():
            k = round(len(indices) / len(examples) * n)
            selected.extend(rng.sample(indices, min(k, len(indices))))
        rng.shuffle(selected)
        selected = selected[:n]
        examples = [examples[i] for i in selected]
    else:
        examples = examples[:args.max_examples]
    out = []
    for ex in examples:
        out.append({
            "question":    ex["question"],
            "gold_answer": ex["answer"],
            "golds":       [ex["answer"]],
            "gold_titles": list(set(ex["supporting_facts"]["title"])),
            "type":        ex["type"],
        })
    return out


def _load_musique(args):
    """MuSiQue validation, answerable only. Aliases → golds (like Hotpot aliases).

    MuSiQue is a READING-COMPREHENSION task: each example ships ~20 candidate
    paragraphs (gold supporting + distractors) and retrieval must happen OVER
    THOSE PARAGRAPHS, not the global 5.4M-doc wiki index (the answer docs are
    not rankable in top-k out of 5.4M). So we carry the per-example paragraphs
    on each dict (key "paragraphs") — main()/eval_example build a tiny PER-EXAMPLE
    Flat index from them for retrieval. See eval_example's musique branch.

    Per-paragraph dict: {"doc_id": f"{ex_i}::{para_i}", "title", "text",
    "is_supporting"}. doc_id is unique within the example (and across examples,
    since it is prefixed by the example index). gold_titles stays None (the recall
    helper recall_ci matches wiki-aligned TITLES against the global index and is
    not meaningful for the local index); recall for musique is set separately in
    eval_example from the supporting-paragraph doc_ids ("gold_doc_ids")."""
    ds = datasets.load_dataset("dgslibisey/MuSiQue", split="validation")
    examples = [ex for ex in ds if ex.get("answerable") is True]
    if args.type != "all":
        examples = [ex for ex in examples
                    if f"{len(ex.get('question_decomposition') or [])}hop" == args.type]
    examples = examples[:args.max_examples]
    out = []
    for ex_i, ex in enumerate(examples):
        answer = ex["answer"]
        aliases = list(ex.get("answer_aliases") or [])
        n_hop = len(ex.get("question_decomposition") or [])
        paragraphs = []
        gold_doc_ids = []
        for para_i, p in enumerate(ex.get("paragraphs") or []):
            doc_id = f"{ex_i}::{para_i}"
            paragraphs.append({
                "doc_id":        doc_id,
                "title":         p.get("title", ""),
                "text":          p.get("paragraph_text", ""),
                "is_supporting": bool(p.get("is_supporting")),
            })
            if p.get("is_supporting"):
                gold_doc_ids.append(doc_id)
        out.append({
            "question":     ex["question"],
            "gold_answer":  answer,
            "golds":        [answer] + aliases,
            "gold_titles":  None,
            "type":         f"{n_hop}hop",
            "paragraphs":   paragraphs,      # per-example retrieval datastore
            "gold_doc_ids": gold_doc_ids,    # supporting-paragraph doc_ids (recall)
        })
    return out


def _load_bamboogle(args):
    """Bamboogle test split. All examples are 2-hop; no gold titles (recall None)."""
    ds = datasets.load_dataset("chiayewken/bamboogle", split="test")
    examples = list(ds)
    if args.type != "all":
        examples = [ex for ex in examples if "2hop" == args.type]
    examples = examples[:args.max_examples]
    out = []
    for ex in examples:
        answer = ex["Answer"]
        out.append({
            "question":    ex["Question"],
            "gold_answer": answer,
            "golds":       [answer],
            "gold_titles": None,
            "type":        "2hop",
        })
    return out


BENCH_LOADERS = {
    "hotpot":    _load_hotpot,
    "musique":   _load_musique,
    "bamboogle": _load_bamboogle,
}


# ── Per-example local retrieval datastore (MuSiQue reading-comprehension) ────────
#
# MuSiQue retrieves from EACH EXAMPLE'S OWN ~20 paragraphs, not the global wiki
# index. We build a tiny in-memory Flat (exact cosine) index per example. A plain
# faiss.IndexFlatIP flows through retrieve_faiss's `else` branch (index.search),
# so retrieve_faiss / make_genq_producer work UNCHANGED on it — no _hnsw_views /
# _use_flat attribute is set, and nprobe is harmlessly ignored by a Flat index.

def build_local_index(paragraphs, encoder):
    """Return (index, row_to_docid, text_map) for this example's paragraphs.

    embs = encoder.encode(texts, normalize_embeddings=True) → cosine == inner
    product on unit vectors → IndexFlatIP gives exact cosine top-k over ~20 vecs
    (trivially fast). doc_ids come from the loader (unique within the example)."""
    texts = [p["text"] for p in paragraphs]
    embs = encoder.encode(texts, normalize_embeddings=True).astype(np.float32)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)
    row_to_docid = [p["doc_id"] for p in paragraphs]
    text_map = {p["doc_id"]: p["text"] for p in paragraphs}
    return index, row_to_docid, text_map


# ── piperag: TRUE PipeRAG pipeline (retrieval || generation), CoT-aware ─────────

async def run_piperag(engine, tokenizer, index, row_to_docid, text_map, encoder,
                      question, docs_d, t_user,
                      top_k_dp, nprobe_high,
                      genq_interval, genq_window, genq_include_q, genq_max_q,
                      split_fn, max_tokens=MAX_TOKENS, stop=None):
    """Decoder-only TRUE PipeRAG: chunked re-generation with retrieval PIPELINED
    (overlapped) with generation, CoT prompt.

    PipeRAG's defining feature is the pipeline: the retrieval for a future chunk is
    launched with a STALE query (the gen-so-far at that point, which cannot see the
    chunk being generated concurrently) and runs HIDDEN under the current chunk's
    decode; its docs are incorporated one round later. This is the retrieval||gen
    overlap real PipeRAG relies on (and the price is 1-round doc staleness) — NOT the
    synchronous FLARE variant (which blocks each round on a fresh-query retrieve).
    Each round after round-0 still re-prefills the generated-so-far (piperag cannot
    inject) — the cost `ours` avoids; total_gen_ms wall-clock sums those re-prefills
    while the overlapped retrieval stays hidden.

    Returns (full_text, all_doc_ids, lat) where lat carries timing + round info.
    """
    stop = stop if stop is not None else STOP_STRINGS

    docs = list(docs_d)
    seen_ids = {d["doc_id"] for d in docs}
    gen_text = ""

    t0 = time.perf_counter()
    t_first = None
    t_last = None
    n_rounds = 0
    n_reprefills = 0          # rounds AFTER round 0 (each re-prefills gen-so-far)
    n_new_docs_total = 0
    retrieve_ms_per_round: list[float] = []
    prefill_ms_per_round: list[float] = []      # per-round (re-)prefill latency = submit→first-token of round
    consecutive_no_new = 0
    total_generated = 0
    stop_reason = "max_tokens"
    # task: retrieval launched last round using a STALE query, running CONCURRENTLY with (hidden
    # under) the previous round's decode — the true-PipeRAG pipeline. Its docs are incorporated
    # one round after the query → gen-as-query's unavoidable staleness.
    pending_retrieval = None

    async def _timed_retrieve(q, seen):
        _t = time.perf_counter()
        d = await asyncio.to_thread(retrieve_faiss, index, row_to_docid, text_map, encoder,
                                    q, top_k_dp, nprobe_high, seen)
        return d, (time.perf_counter() - _t) * 1000.0        # ACTUAL retrieval compute (runs || decode)

    while total_generated < max_tokens and n_rounds < (genq_max_q + 1):
        # ── incorporate docs from the retrieval that OVERLAPPED the previous round's decode ──
        if pending_retrieval is not None:
            new_docs, _ret_ms = await pending_retrieval          # ~free: already ran under last decode
            pending_retrieval = None
            retrieve_ms_per_round.append(_ret_ms)                # actual retrieval compute (hidden under decode)
            new_docs = [d for d in new_docs if d["doc_id"] not in seen_ids][:top_k_dp]
            if new_docs:
                docs.extend(new_docs)
                seen_ids.update(d["doc_id"] for d in new_docs)
                n_new_docs_total += len(new_docs)
                consecutive_no_new = 0
            else:
                consecutive_no_new += 1
            if consecutive_no_new >= 2:
                stop_reason = "no_new_docs"
        else:
            retrieve_ms_per_round.append(0.0)

        # ── build prompt = [instr][all docs][question + CoT cue] + gen-so-far ──
        ctx_ids, q_ids = split_fn(tokenizer, docs, question)
        gen_ids = (tokenizer.encode(gen_text, add_special_tokens=False)
                   if gen_text else [])
        prompt_ids = ctx_ids + q_ids + gen_ids

        remaining = max_tokens - total_generated
        round_tokens = min(genq_interval, remaining)
        if round_tokens <= 0:
            break
        if n_rounds > 0:
            n_reprefills += 1                                # every round after round-0 re-prefills gen-so-far
        # ── PipeRAG pipeline: launch the NEXT retrieval NOW with the current gen-so-far as a STALE
        #    query (it cannot see the chunk about to be generated); it runs concurrently with — and
        #    is hidden under — THIS chunk's decode, and is incorporated at the next round. This is
        #    the true retrieval||generation overlap, unlike the synchronous FLARE variant. ──
        if gen_text and consecutive_no_new < 2 and n_rounds < genq_max_q:
            _q = build_genq_query(question, gen_text, genq_window, genq_include_q)
            pending_retrieval = asyncio.create_task(_timed_retrieve(_q, list(seen_ids)))
        params = SamplingParams(max_tokens=round_tokens, temperature=0.0, stop=stop)

        chunk_text = ""
        chunk_n = 0
        hit_stop = False
        _round_submit = time.perf_counter()        # this round's (re-)prefill starts on submit
        _round_first = None
        async for out in engine.generate(
                {"prompt_token_ids": prompt_ids}, params,
                request_id=str(uuid.uuid4())):
            now = time.perf_counter()
            if _round_first is None:
                _round_first = now                 # first token of THIS round = end of its (re-)prefill
            if t_first is None:
                t_first = now          # round-0 first token = user-facing TTFT
            t_last = now
            chunk_text = out.outputs[0].text
            chunk_n = (len(out.outputs[0].token_ids)
                       if out.outputs[0].token_ids else 0)
            if out.outputs[0].finish_reason == "stop":
                hit_stop = True
        prefill_ms_per_round.append((_round_first - _round_submit) * 1000.0 if _round_first else 0.0)

        gen_text += chunk_text
        total_generated += chunk_n
        n_rounds += 1

        if hit_stop or chunk_n == 0:
            stop_reason = "stop_string" if hit_stop else "empty_chunk"
            break
        if consecutive_no_new >= 2:
            break

    # drain a dangling overlapped retrieval (loop ended before it was incorporated)
    if pending_retrieval is not None:
        try:
            await pending_retrieval
        except Exception:
            pass

    ttft_ms   = (t_first - t0)     * 1000 if t_first else None
    uttft_ms  = (t_first - t_user) * 1000 if t_first else None
    total_ms  = (t_last  - t0)     * 1000 if t_last  else None
    decode_ms = (t_last  - t_first) * 1000 if (t_first and t_last) else None

    lat = {
        "ttft_ms":              ttft_ms,
        "user_ttft_ms":         uttft_ms,
        "decode_ms":            decode_ms,
        "total_gen_ms":         total_ms,
        "num_generated":        total_generated,
        "n_rounds":             n_rounds,
        "n_reprefills":         n_reprefills,
        "n_new_docs":           n_new_docs_total,
        "retrieve_ms_per_round": retrieve_ms_per_round,
        "retrieve_ms_total":    float(sum(retrieve_ms_per_round)),
        "prefill_ms_per_round": prefill_ms_per_round,               # per-round (re-)prefill latency
        "total_prefill_ms":     float(sum(prefill_ms_per_round)),   # ours-analog = ttft (1 prefill); piperag = ttft + Σ re-prefills
        "stop_reason":          stop_reason,
    }
    return gen_text, [d["doc_id"] for d in docs], lat


# ── ours: continuous gen-as-query streaming KV-inject, CoT-aware ────────────────

async def run_ours(engine, tokenizer, index, row_to_docid, text_map, encoder,
                   question, docs_d, t_user,
                   top_k, top_k_dp, nprobe_high,
                   genq_interval, genq_window, genq_include_q, genq_max_q,
                   split_fn, max_tokens=MAX_TOKENS, stop=None):
    """Continuous gen-as-query via streaming KV-inject with a CoT prompt.

    COPIED from eval_piperag_genq.run_ours — identical mechanism (the gen-as-query
    producer is IMPORTED, make_genq_producer). The only change: the CoT
    `split_fn` is passed to run_masked_pad_streaming_inject so the continuous
    decode reasons step by step. Returns (text, dp_ids, lat).
    """
    gen_text_holder = {"text": "", "n": 0}
    diag: dict = {}
    producer = make_genq_producer(
        index, row_to_docid, text_map, encoder, question, docs_d, gen_text_holder,
        top_k, top_k_dp, nprobe_high,
        genq_interval, genq_window, genq_include_q, genq_max_q, diag)

    text, dp_ids, lat = await run_masked_pad_streaming_inject(
        engine, tokenizer, docs_d, question, producer, t_user,
        max_d_prime=MAX_D_PRIME, max_tokens=max_tokens,
        stop=stop if stop is not None else STOP_STRINGS,
        split_fn=split_fn,
        gen_text_holder=gen_text_holder)

    lat["n_genq_queries"]    = diag.get("n_genq_queries", 0)
    lat["genq_retrieve_ms"]  = diag.get("retrieve_ms_total", 0.0)
    lat["genq_query_log"]    = diag.get("query_log", [])
    return text, dp_ids, lat


# ── Per-example evaluation ──────────────────────────────────────────────────────

async def eval_example(
    idx, question, gold_answer, golds, gold_titles, qtype,
    engine, tokenizer, index, row_to_docid, text_map, encoder,
    method, top_k, top_k_dp, nprobe_high,
    genq_interval, genq_window, genq_include_q, genq_max_q,
    split_fn, paragraphs=None, gold_doc_ids=None,
):
    t_user = time.perf_counter()
    result = {"idx": idx, "question": question,
              "gold_answer": gold_answer, "golds": golds, "type": qtype}

    # MuSiQue: retrieve from THIS example's own ~20 paragraphs (reading
    # comprehension), NOT the global wiki index. Build a tiny per-example Flat
    # index and use it in place of (index, row_to_docid, text_map) below — the
    # encoder is the SAME global SentenceTransformer. hotpot / bamboogle keep the
    # global (index, row_to_docid, text_map) passed in from main() unchanged.
    # Encode is offloaded to a thread (mirrors the retrieval offloads) so the
    # ~20-vector build doesn't block the event loop.
    if paragraphs is not None:
        index, row_to_docid, text_map = await asyncio.to_thread(
            build_local_index, paragraphs, encoder)

    # Initial D: retrieve once with the question (top_k @ nprobe_high). All three
    # methods start from the SAME initial doc set for a fair comparison.
    docs_d = await asyncio.to_thread(
        retrieve_faiss, index, row_to_docid, text_map, encoder,
        question, top_k, nprobe_high)
    if not docs_d:
        return {**result, "skipped": True}
    d_ids = [d["doc_id"] for d in docs_d]

    if method == "vanilla":
        # Standard RAG: retrieve once, generate the whole CoT. No gen-as-query.
        text, lat = await run_static_rag(
            engine, tokenizer, docs_d, question, t_user,
            max_tokens=MAX_TOKENS, stop=STOP_STRINGS, split_fn=split_fn)
        all_ids = d_ids
        dp_ids = []

    elif method == "piperag":
        text, all_ids, lat = await run_piperag(
            engine, tokenizer, index, row_to_docid, text_map, encoder,
            question, docs_d, t_user,
            top_k_dp=top_k_dp, nprobe_high=nprobe_high,
            genq_interval=genq_interval, genq_window=genq_window,
            genq_include_q=genq_include_q, genq_max_q=genq_max_q,
            split_fn=split_fn, max_tokens=MAX_TOKENS, stop=STOP_STRINGS)
        dp_ids = [i for i in all_ids if i not in set(d_ids)]

    elif method == "ours":
        text, dp_ids, lat = await run_ours(
            engine, tokenizer, index, row_to_docid, text_map, encoder,
            question, docs_d, t_user,
            top_k=top_k, top_k_dp=top_k_dp, nprobe_high=nprobe_high,
            genq_interval=genq_interval, genq_window=genq_window,
            genq_include_q=genq_include_q, genq_max_q=genq_max_q,
            split_fn=split_fn, max_tokens=MAX_TOKENS, stop=STOP_STRINGS)
        all_ids = d_ids + dp_ids

    else:
        raise ValueError(f"Unknown method: {method}")

    # The generation is a CoT — extract the final short answer before scoring.
    answer = extract_cot_answer(text)
    # Recall: HotpotQA uses recall_ci over wiki-aligned gold TITLES. MuSiQue has
    # no wiki-aligned titles (gold_titles=None) but the local index doc_ids ARE
    # known, so recall is measured directly as the fraction of supporting-paragraph
    # doc_ids present in the retrieved set. Bamboogle keeps None (recall skipped).
    if gold_doc_ids is not None:
        gset = set(gold_doc_ids)
        recall_d    = (len(gset & set(d_ids))  / len(gset)) if gset else None
        recall_d_dp = (len(gset & set(all_ids)) / len(gset)) if gset else None
    else:
        recall_d    = recall_ci(d_ids,   gold_titles)
        recall_d_dp = recall_ci(all_ids, gold_titles)
    result.update({
        "method": method,
        "d_doc_ids": d_ids, "dp_doc_ids": dp_ids,
        "text": text,                       # full CoT
        "answer": answer,                   # extracted final answer
        # gold_titles is None for benches with no wiki-aligned titles (MuSiQue /
        # Bamboogle) → recall_ci returns None, so recall is skipped gracefully.
        # For MuSiQue recall uses the local supporting-paragraph doc_ids (above).
        "recall_d":    recall_d,
        "recall_d_dp": recall_d_dp,
        # Primary EM = substring EM against the FULL golds list (answer + aliases);
        # for HotpotQA golds == [gold_answer] so this equals the old exact_match.
        # F1 = MAX over golds using the SAME token_f1 fn (single-gold == old value).
        "em":     em_against_any(answer, golds),
        "tok_f1": (max(token_f1(answer, g) for g in golds) if golds else 0.0),
        **{f"genq_{k}": v for k, v in lat.items()},
    })
    return result


# ── Summary printing ────────────────────────────────────────────────────────────

def print_summary(results: list[dict], method: str):
    valid = [r for r in results if not r.get("skipped") and not r.get("error")]
    if not valid:
        print("No valid results.")
        return
    em   = mean([r.get("em")          for r in valid])
    f1   = mean([r.get("tok_f1")      for r in valid])
    r_d  = mean([r.get("recall_d")    for r in valid])
    r_dp = mean([r.get("recall_d_dp") for r in valid])
    ttft = mean([r.get("genq_ttft_ms")       for r in valid])
    tot  = mean([r.get("genq_total_gen_ms")  for r in valid])
    ngen = mean([r.get("genq_num_generated") for r in valid])

    print(f"\n=== HotpotQA Exp3 gen-as-query (CoT) [{method}] "
          f"({len(valid)}/{len(results)} valid) ===")
    print(f"  EM: {em:.3f}  Token-F1: {f1:.3f}")
    print(f"  Recall@D : {r_d:.3f}  Recall@D+D': {r_dp:.3f}")
    print(f"  TTFT: {ttft:.1f}ms  Total gen: {tot:.0f}ms  avg {ngen:.1f} tok")
    if method == "piperag":
        nr  = mean([r.get("genq_n_rounds")          for r in valid])
        nrp = mean([r.get("genq_n_reprefills")      for r in valid])
        rms = mean([r.get("genq_retrieve_ms_total") for r in valid])
        print(f"  Rounds: {nr:.1f}  Re-prefills: {nrp:.1f}  Retrieve: {rms:.1f}ms")
    if method == "ours":
        ci = mean([r.get("genq_chunks_injected")  for r in valid])
        nq = mean([r.get("genq_n_genq_queries")   for r in valid])
        print(f"  Chunks injected: {ci:.1f}  gen-as-query rounds: {nq:.1f}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index",         default="data/faiss_wiki/index.ivf")
    parser.add_argument("--doc-ids",       default="data/faiss_wiki/doc_ids.txt")
    parser.add_argument("--texts",         default="data/faiss_wiki/texts.jsonl")
    parser.add_argument("--method",        default="ours",
                        choices=["vanilla", "piperag", "ours"])
    parser.add_argument("--bench",         default="hotpot",
                        choices=["hotpot", "musique", "bamboogle"],
                        help="multi-hop benchmark (default: hotpot — UNCHANGED behavior)")
    parser.add_argument("--type",          default="all",
                        help="question type / hop-count filter (default: all). "
                             "hotpot: all|bridge|comparison; musique: all|<n>hop; "
                             "bamboogle: all|2hop")
    parser.add_argument("--top-k",         type=int, default=DEFAULT_TOP_K,
                        help="initial D docs from the question (default: 2; "
                             "HotpotQA has 2 gold docs)")
    parser.add_argument("--top-k-dp",      type=int, default=DEFAULT_TOP_KDP,
                        help="NEW docs to fetch per gen-as-query round (default: 2)")
    parser.add_argument("--nprobe-low",    type=int, default=1,
                        help="(kept for CLI parity; gen-as-query uses nprobe_high)")
    parser.add_argument("--nprobe-high",   type=int, default=64,
                        help="nprobe (HNSW: efSearch) for all retrievals (default: 64)")
    parser.add_argument("--max-examples",  type=int, default=200)
    parser.add_argument("--warmup",        type=int, default=0,
                        help="Tag first N records is_warmup=True so analysis can drop them")
    parser.add_argument("--output",        default=None)
    parser.add_argument("--gpu",           default="0")
    parser.add_argument("--model",         default=None)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--no-chat-template", action="store_true",
                        help="Use raw prompt (no chat template, no system prompt)")
    parser.add_argument("--stratified-sample", action="store_true",
                        help="Stratified sample by type (bridge/comparison) with seed=42")
    # gen-as-query knobs (override the module-level env defaults)
    parser.add_argument("--genq-interval",     type=int, default=GENQ_INTERVAL,
                        help="re-query cadence in generated tokens (default: 48)")
    parser.add_argument("--genq-window",       type=int, default=GENQ_QUERY_WINDOW,
                        help="trailing CHARS of gen text used as query (default: 200)")
    parser.add_argument("--genq-include-question", type=int, default=int(GENQ_INCLUDE_QUESTION),
                        help="1 = prefix query with the original question (default: 1)")
    parser.add_argument("--genq-max-queries",  type=int, default=GENQ_MAX_QUERIES,
                        help="hard cap on gen-as-query rounds (default: 8)")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)
    if args.no_chat_template:
        eval_common.USE_CHAT_TEMPLATE = False

    genq_include_q = bool(args.genq_include_question)
    split_fn = make_hotpot_cot_split_fn()

    # MuSiQue retrieves from EACH EXAMPLE'S OWN paragraphs (reading
    # comprehension) → a tiny per-example Flat index is built in eval_example.
    # So SKIP loading the 22GB global wiki index / doc_ids / texts for musique
    # (encoder + tokenizer + model are still needed). hotpot / bamboogle load the
    # global wiki index exactly as before.
    if args.bench != "musique":
        print(f"Loading FAISS index: {args.index}")
        index = faiss.read_index(args.index)
        print(f"  {index.ntotal} vectors, type={type(index).__name__}" +
              (f", nlist={index.nlist}" if hasattr(index, "nlist") else ", HNSW"))

        print("Loading doc_ids...")
        with open(args.doc_ids) as f:
            row_to_docid = [line.strip() for line in f]

        print(f"Loading texts: {args.texts}")
        text_map = load_text_map(args.texts)
        print(f"  {len(text_map)} docs loaded")
    else:
        # Per-example local indices are built in eval_example; no global index.
        print("bench=musique: per-example local retrieval — skipping global "
              "wiki index / doc_ids / texts load.")
        index, row_to_docid, text_map = None, None, None

    print(f"Loading encoder: {EMBED_MODEL}")
    encoder = SentenceTransformer(EMBED_MODEL)

    model_path = args.model or MODEL_PATH
    print(f"Starting vLLM engine: {model_path.rstrip('/').split('/')[-1]}")
    os.environ["VLLM_USE_V1"] = "1"
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    # APC ON via injection-aware mode (same gating as eval_asqa/eval_hotpot_stream).
    # EITHER toggle enables vLLM prefix caching.
    _enable_prefix_cache = (
        bool(int(os.environ.get("SKIPPAD_PREFIX_CACHE_FIX", "0")))
        or bool(int(os.environ.get("SKIPPAD_INJECTION_AWARE_APC", "0"))))
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=model_path,
        tensor_parallel_size=args.tp,
        dtype="float16",
        gpu_memory_utilization=0.85,
        max_model_len=args.max_model_len,
        enable_prefix_caching=_enable_prefix_cache,
    ))
    tokenizer = asyncio.get_event_loop().run_until_complete(engine.get_tokenizer())

    print(f"Loading {args.bench} examples...")
    examples = BENCH_LOADERS[args.bench](args)   # uniform list of example dicts
    print(f"  {len(examples)} examples  bench={args.bench}  type={args.type}  method={args.method}  "
          f"top_k={args.top_k}  top_k_dp={args.top_k_dp}  nprobe_high={args.nprobe_high}")
    print(f"  genq_interval={args.genq_interval}  genq_window={args.genq_window}chars  "
          f"include_question={genq_include_q}  max_queries={args.genq_max_queries}")

    model_tag = model_path.rstrip("/").split("/")[-1].lower().replace(".", "_")
    # hotpot keeps results/exp3_hotpot/ (don't break existing files); other
    # benches go to results/exp3_<bench>/.
    out_path = (args.output or
                f"results/exp3_{args.bench}/{model_tag}/{args.method}"
                f"_{args.type}_k{args.top_k}_dp{args.top_k_dp}_np{args.nprobe_high}"
                f"_gi{args.genq_interval}.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    saver = ResumableJSONL(out_path)
    if saver.skip_count > 0:
        print(f"  Resume: {saver.skip_count} examples already done in {out_path}, "
              f"skipping to idx={saver.skip_count}")

    async def run_all():
        for i, ex in enumerate(tqdm(examples, desc=args.method)):
            if saver.should_skip(i):
                continue
            question    = ex["question"]
            gold_answer = ex["gold_answer"]
            golds       = ex["golds"]
            gold_titles = ex["gold_titles"]    # None for musique/bamboogle
            qtype       = ex["type"]
            # musique only: per-example paragraphs + supporting doc_ids (both None
            # for hotpot/bamboogle → eval_example uses the global index unchanged).
            paragraphs   = ex.get("paragraphs")
            gold_doc_ids = ex.get("gold_doc_ids")
            try:
                r = await eval_example(
                    i, question, gold_answer, golds, gold_titles, qtype,
                    engine, tokenizer, index, row_to_docid, text_map, encoder,
                    method=args.method, top_k=args.top_k, top_k_dp=args.top_k_dp,
                    nprobe_high=args.nprobe_high,
                    genq_interval=args.genq_interval, genq_window=args.genq_window,
                    genq_include_q=genq_include_q, genq_max_q=args.genq_max_queries,
                    split_fn=split_fn,
                    paragraphs=paragraphs, gold_doc_ids=gold_doc_ids,
                )
            except Exception as e:
                import traceback; traceback.print_exc()
                r = {"idx": i, "question": question, "error": str(e)}
            if i < args.warmup:
                r["is_warmup"] = True
            saver.save(r)

            if (i + 1) % 20 == 0:
                results_so_far = saver.current_results()
                valid = [x for x in results_so_far
                         if not x.get("skipped") and not x.get("error")]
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
