"""
Experiment 3: generation-as-query (RETRO / FLARE / PipeRAG-style) retrieval.

RETRO / PipeRAG perform PERIODIC retrieval DURING a single long generation,
using the generated-so-far as the retrieval query (generation-as-query). A
decoder-only LLM cannot do RETRO's chunked cross-attention natively, so it is
EMULATED by chunking the generation. We compare, on ASQA (single-turn long-form
QA — multi-sentence answers, long enough for several retrieval points):

Methods
-------
vanilla   Standard RAG. Retrieve once with the question (top_k, nprobe_high),
          generate the WHOLE answer. No gen-as-query. Baseline.
          → eval_common.run_static_rag

piperag   "Case 1" decoder-only emulation = CHUNKED RE-GENERATION (= FLARE):
          generate GENQ_INTERVAL tokens, take the generated-so-far (last
          segment, optionally prefixed with the question) as the query,
          retrieve top_k_dp NEW docs, RE-FORM the prompt with ALL accumulated
          docs PREPENDED as context (docs before question + generated-so-far),
          and continue generating. The generated-so-far is RE-PREFILLED each
          chunk (RoPE position shift is automatic in the engine). Repeat until
          stop / MAX_TOKENS. Docs grow each round. No special engine code —
          plain engine.generate() loop.
          → driven locally here via engine.generate() (mimics run_static_rag)

ours      Single CONTINUOUS generation via the existing streaming-inject
          machinery, but with GEN-AS-QUERY: a producer reads the
          generated-so-far (via gen_text_holder) and re-queries with it;
          retrieved docs are KV-INJECTED into reserved PAD slots mid-generation
          (no re-prefill, docs in proper context position, same continuous
          decode). → eval_common.run_masked_pad_streaming_inject

The foundation hook (gen_text_holder) was already added to
run_masked_pad_streaming_inject in eval_common.py: run_main updates
gen_text_holder["text"] / ["n"] every decode step when the dict is passed.

ASQA Metrics
------------
ROUGE-L   vs gold long-form answers (max over annotators)
Disambig  fraction of qa_pairs sub-questions whose short answer in prediction
DR        sqrt(ROUGE-L * Disambig) — ASQA main metric
Recall@D / Recall@D+D'   gold Wikipedia titles found in retrieved set(s)

NEW knobs (env or argparse)
---------------------------
GENQ_INTERVAL          how often to re-query (tokens). Default 48.
                       piperag: max_tokens per round. ours: re-query when
                       gen_text_holder["n"] grows by >= this since last query.
GENQ_QUERY_WINDOW      how many trailing CHARACTERS of generated text become
                       the query. Default 200. (We slice on chars — robust and
                       tokenizer-free; documented choice.)
GENQ_INCLUDE_QUESTION  1 = prefix the query with the original question
                       ("question + ' ' + last-window-of-gen"). Default 1.
GENQ_MAX_QUERIES       hard cap on # of gen-as-query rounds (safety). Default 8.

Usage
-----
python scripts/eval_piperag_genq.py \\
  --method ours --top-k 3 --top-k-dp 2 \\
  --nprobe-low 1 --nprobe-high 64 \\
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
    _split_rag_prompt, run_static_rag,
    run_masked_pad_streaming_inject,
)
# Reuse ASQA data loading / retrieval / metrics from eval_asqa so this new
# script stays consistent with the existing judge/metrics pipeline. These names
# were confirmed importable by reading scripts/eval_asqa.py.
from eval_asqa import (
    load_text_map, retrieve_faiss, recall_ci, disambig, dr_score, best_rouge_l,
)
from vllm import SamplingParams


# ── Config ─────────────────────────────────────────────────────────────────────

DEFAULT_TOP_K   = 3
DEFAULT_TOP_KDP = 2
MAX_D_PRIME     = int(os.environ.get("SKIPPAD_MAX_D_PRIME", 64))   # PAD blocks for D'
MAX_TOKENS      = 300
STOP_STRINGS    = ["!!!!"]   # ASQA needs multi-sentence answers — don't stop on \n\n

# Generation-as-query knobs (env overridable; CLI flags override env below).
GENQ_INTERVAL         = int(os.environ.get("GENQ_INTERVAL", 48))
GENQ_QUERY_WINDOW     = int(os.environ.get("GENQ_QUERY_WINDOW", 200))   # trailing CHARS
GENQ_INCLUDE_QUESTION = bool(int(os.environ.get("GENQ_INCLUDE_QUESTION", 1)))
GENQ_MAX_QUERIES      = int(os.environ.get("GENQ_MAX_QUERIES", 8))


# ── Generation-as-query helpers ─────────────────────────────────────────────────

def build_genq_query(question: str, gen_text: str,
                     window_chars: int, include_question: bool) -> str:
    """Compose the retrieval query from the generated-so-far.

    Uses the LAST `window_chars` characters of generated text (tokenizer-free,
    robust). Optionally prefixed with the original question (FLARE/PipeRAG both
    keep the question in-context for the retrieval query)."""
    seg = (gen_text or "")[-window_chars:].strip()
    if include_question and question:
        return f"{question} {seg}".strip() if seg else question
    return seg or question


# ── piperag: Case-1 chunked re-generation (= FLARE) ─────────────────────────────

async def run_piperag(engine, tokenizer, index, row_to_docid, text_map, encoder,
                      question, docs_d, t_user,
                      top_k_dp, nprobe_high,
                      genq_interval, genq_window, genq_include_q, genq_max_q,
                      max_tokens=MAX_TOKENS, stop=None):
    """Decoder-only PipeRAG "Case 1": chunked re-generation.

    Round 0: docs = docs_d (top_k @ question). Generate up to genq_interval
             tokens. TTFT of round 0 = user-facing first-token time.
    Round i: query = (question + last segment of gen-so-far); retrieve top_k_dp
             NEW docs (dedup); ADD to docs list; re-form prompt =
             [instr][all docs][question][generated-so-far]; generate
             genq_interval more tokens (the gen-so-far re-prefill is automatic).
    Stop when total generated >= max_tokens OR a stop string hit OR no new docs
    for 2 consecutive rounds OR genq_max_q rounds reached.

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
    consecutive_no_new = 0
    total_generated = 0
    stop_reason = "max_tokens"

    while total_generated < max_tokens and n_rounds < (genq_max_q + 1):
        # ── retrieve (skip round 0: docs_d already supplied) ──
        if n_rounds > 0:
            query = build_genq_query(question, gen_text, genq_window, genq_include_q)
            _tr = time.perf_counter()
            new_docs = await asyncio.to_thread(
                retrieve_faiss, index, row_to_docid, text_map, encoder,
                query, top_k_dp, nprobe_high, list(seen_ids))
            retrieve_ms_per_round.append((time.perf_counter() - _tr) * 1000.0)
            new_docs = [d for d in new_docs if d["doc_id"] not in seen_ids][:top_k_dp]
            if new_docs:
                docs.extend(new_docs)
                seen_ids.update(d["doc_id"] for d in new_docs)
                n_new_docs_total += len(new_docs)
                consecutive_no_new = 0
            else:
                consecutive_no_new += 1
            n_reprefills += 1
            if consecutive_no_new >= 2:
                stop_reason = "no_new_docs"
                # still finish generating this round to use the time budget
        else:
            retrieve_ms_per_round.append(0.0)

        # ── build prompt = [instr][all docs][question] + generated-so-far ──
        ctx_ids, q_ids = _split_rag_prompt(tokenizer, docs, question)
        gen_ids = (tokenizer.encode(gen_text, add_special_tokens=False)
                   if gen_text else [])
        prompt_ids = ctx_ids + q_ids + gen_ids

        remaining = max_tokens - total_generated
        round_tokens = min(genq_interval, remaining)
        if round_tokens <= 0:
            break
        params = SamplingParams(max_tokens=round_tokens, temperature=0.0, stop=stop)

        chunk_text = ""
        chunk_n = 0
        hit_stop = False
        async for out in engine.generate(
                {"prompt_token_ids": prompt_ids}, params,
                request_id=str(uuid.uuid4())):
            now = time.perf_counter()
            if t_first is None:
                t_first = now          # round-0 first token = user-facing TTFT
            t_last = now
            chunk_text = out.outputs[0].text
            chunk_n = (len(out.outputs[0].token_ids)
                       if out.outputs[0].token_ids else 0)
            if out.outputs[0].finish_reason == "stop":
                hit_stop = True

        gen_text += chunk_text
        total_generated += chunk_n
        n_rounds += 1

        if hit_stop or chunk_n == 0:
            stop_reason = "stop_string" if hit_stop else "empty_chunk"
            break
        if consecutive_no_new >= 2:
            break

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
        "stop_reason":          stop_reason,
    }
    return gen_text, [d["doc_id"] for d in docs], lat


# ── ours: continuous gen-as-query streaming KV-inject ───────────────────────────

def make_genq_producer(index, row_to_docid, text_map, encoder,
                       question, docs_d, gen_text_holder,
                       top_k, top_k_dp, nprobe_high,
                       genq_interval, genq_window, genq_include_q, genq_max_q,
                       diag: dict):
    """Build the docs_chunk_gen async-generator that does GEN-AS-QUERY.

    Polls gen_text_holder["n"]; whenever it has grown by >= genq_interval since
    the last query, builds the query from gen_text_holder["text"] (last window +
    optional question), retrieves top_k+top_k_dp via retrieve_faiss at
    nprobe_high (in a thread), and yields the NEW docs (dedup vs already-yielded
    AND vs initial D). Stops when generation has finished (gen_text_holder stops
    growing for a while) or genq_max_q queries reached.
    """
    seen_ids = {d["doc_id"] for d in docs_d}
    diag.setdefault("n_genq_queries", 0)
    diag.setdefault("retrieve_ms_total", 0.0)
    diag.setdefault("query_log", [])

    POLL_S = 0.02              # event-loop-friendly poll interval
    # Completion heuristic: if n hasn't grown for this many consecutive polls,
    # assume the main decode has finished and stop producing.
    STALL_POLLS = int(os.environ.get("GENQ_STALL_POLLS", "30"))   # ~0.6s of no growth

    async def docs_chunk_gen():
        last_query_n = 0
        last_seen_n = -1
        stall = 0
        while True:
            n = gen_text_holder.get("n", 0)
            # ── completion detection: n plateaued ──
            if n == last_seen_n:
                stall += 1
                if stall >= STALL_POLLS:
                    break
            else:
                stall = 0
                last_seen_n = n

            if diag["n_genq_queries"] >= genq_max_q:
                break

            if n - last_query_n >= genq_interval:
                query = build_genq_query(
                    question, gen_text_holder.get("text", ""),
                    genq_window, genq_include_q)
                _tr = time.perf_counter()
                docs_merged = await asyncio.to_thread(
                    retrieve_faiss, index, row_to_docid, text_map, encoder,
                    query, top_k + top_k_dp, nprobe_high, list(seen_ids))
                diag["retrieve_ms_total"] += (time.perf_counter() - _tr) * 1000.0
                new_docs = [d for d in docs_merged
                            if d["doc_id"] not in seen_ids][:top_k_dp]
                last_query_n = n
                diag["n_genq_queries"] += 1
                diag["query_log"].append({
                    "at_n":   n,
                    "query":  query[:120],
                    "n_new":  len(new_docs),
                })
                if new_docs:
                    seen_ids.update(d["doc_id"] for d in new_docs)
                    yield new_docs
            await asyncio.sleep(POLL_S)

    return docs_chunk_gen()


async def run_ours(engine, tokenizer, index, row_to_docid, text_map, encoder,
                   question, docs_d, t_user,
                   top_k, top_k_dp, nprobe_high,
                   genq_interval, genq_window, genq_include_q, genq_max_q,
                   max_tokens=MAX_TOKENS, stop=None):
    """Continuous gen-as-query via streaming KV-inject. Returns (text, dp_ids, lat)."""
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
        gen_text_holder=gen_text_holder)

    lat["n_genq_queries"]    = diag.get("n_genq_queries", 0)
    lat["genq_retrieve_ms"]  = diag.get("retrieve_ms_total", 0.0)
    lat["genq_query_log"]    = diag.get("query_log", [])
    return text, dp_ids, lat


# ── Per-example evaluation ──────────────────────────────────────────────────────

async def eval_example(
    idx, question, gold_titles, annotations, qa_pairs,
    engine, tokenizer, index, row_to_docid, text_map, encoder,
    method, top_k, top_k_dp, nprobe_low, nprobe_high,
    genq_interval, genq_window, genq_include_q, genq_max_q,
):
    t_user = time.perf_counter()
    gold_answer = annotations[0]["long_answer"] if annotations else ""
    result = {"idx": idx, "question": question, "gold_answer": gold_answer}

    # Initial D: retrieve once with the question (top_k @ nprobe_high). All three
    # methods start from the SAME initial doc set for a fair comparison.
    docs_d = await asyncio.to_thread(
        retrieve_faiss, index, row_to_docid, text_map, encoder,
        question, top_k, nprobe_high)
    if not docs_d:
        return {**result, "skipped": True}
    d_ids = [d["doc_id"] for d in docs_d]

    if method == "vanilla":
        # Standard RAG: retrieve once, generate the whole answer. No gen-as-query.
        text, lat = await run_static_rag(
            engine, tokenizer, docs_d, question, t_user,
            max_tokens=MAX_TOKENS, stop=STOP_STRINGS)
        all_ids = d_ids
        result.update({
            "method": "vanilla",
            "d_doc_ids": d_ids, "dp_doc_ids": [],
            "answer": text, "text": text,
            "recall_d":    recall_ci(d_ids, gold_titles),
            "recall_d_dp": recall_ci(all_ids, gold_titles),
            "rouge_l":  best_rouge_l(text, annotations),
            "disambig": disambig(text, qa_pairs),
            **{f"genq_{k}": v for k, v in lat.items()},
        })

    elif method == "piperag":
        text, all_ids, lat = await run_piperag(
            engine, tokenizer, index, row_to_docid, text_map, encoder,
            question, docs_d, t_user,
            top_k_dp=top_k_dp, nprobe_high=nprobe_high,
            genq_interval=genq_interval, genq_window=genq_window,
            genq_include_q=genq_include_q, genq_max_q=genq_max_q,
            max_tokens=MAX_TOKENS, stop=STOP_STRINGS)
        dp_ids = [i for i in all_ids if i not in set(d_ids)]
        result.update({
            "method": "piperag",
            "d_doc_ids": d_ids, "dp_doc_ids": dp_ids,
            "answer": text, "text": text,
            "recall_d":    recall_ci(d_ids, gold_titles),
            "recall_d_dp": recall_ci(all_ids, gold_titles),
            "rouge_l":  best_rouge_l(text, annotations),
            "disambig": disambig(text, qa_pairs),
            **{f"genq_{k}": v for k, v in lat.items()},
        })

    elif method == "ours":
        text, dp_ids, lat = await run_ours(
            engine, tokenizer, index, row_to_docid, text_map, encoder,
            question, docs_d, t_user,
            top_k=top_k, top_k_dp=top_k_dp, nprobe_high=nprobe_high,
            genq_interval=genq_interval, genq_window=genq_window,
            genq_include_q=genq_include_q, genq_max_q=genq_max_q,
            max_tokens=MAX_TOKENS, stop=STOP_STRINGS)
        all_ids = d_ids + dp_ids
        result.update({
            "method": "ours",
            "d_doc_ids": d_ids, "dp_doc_ids": dp_ids,
            "answer": text, "text": text,
            "recall_d":    recall_ci(d_ids, gold_titles),
            "recall_d_dp": recall_ci(all_ids, gold_titles),
            "rouge_l":  best_rouge_l(text, annotations),
            "disambig": disambig(text, qa_pairs),
            **{f"genq_{k}": v for k, v in lat.items()},
        })

    else:
        raise ValueError(f"Unknown method: {method}")

    result["dr"] = dr_score(result.get("rouge_l"), result.get("disambig"))
    return result


# ── Summary printing ────────────────────────────────────────────────────────────

def print_summary(results: list[dict], method: str):
    valid = [r for r in results if not r.get("skipped") and not r.get("error")]
    if not valid:
        print("No valid results.")
        return
    rl   = mean([r.get("rouge_l")     for r in valid])
    dis  = mean([r.get("disambig")    for r in valid])
    dr   = mean([r.get("dr")          for r in valid])
    r_d  = mean([r.get("recall_d")    for r in valid])
    r_dp = mean([r.get("recall_d_dp") for r in valid])
    ttft = mean([r.get("genq_ttft_ms")      for r in valid])
    tot  = mean([r.get("genq_total_gen_ms") for r in valid])
    ngen = mean([r.get("genq_num_generated") for r in valid])

    print(f"\n=== ASQA Exp3 gen-as-query [{method}] "
          f"({len(valid)}/{len(results)} valid) ===")
    print(f"  DR score : {dr:.3f}  (ROUGE-L={rl:.3f}, Disambig={dis:.3f})")
    print(f"  Recall@D : {r_d:.3f}  Recall@D+D': {r_dp:.3f}")
    print(f"  TTFT: {ttft:.1f}ms  Total gen: {tot:.0f}ms  avg {ngen:.1f} tok")
    if method == "piperag":
        nr = mean([r.get("genq_n_rounds")    for r in valid])
        nrp = mean([r.get("genq_n_reprefills") for r in valid])
        rms = mean([r.get("genq_retrieve_ms_total") for r in valid])
        print(f"  Rounds: {nr:.1f}  Re-prefills: {nrp:.1f}  Retrieve: {rms:.1f}ms")
    if method == "ours":
        ci  = mean([r.get("genq_chunks_injected") for r in valid])
        nq  = mean([r.get("genq_n_genq_queries")  for r in valid])
        print(f"  Chunks injected: {ci:.1f}  gen-as-query rounds: {nq:.1f}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index",         default="data/faiss_wiki/index.ivf")
    parser.add_argument("--doc-ids",       default="data/faiss_wiki/doc_ids.txt")
    parser.add_argument("--texts",         default="data/faiss_wiki/texts.jsonl")
    parser.add_argument("--method",        default="ours",
                        choices=["vanilla", "piperag", "ours"])
    parser.add_argument("--top-k",         type=int, default=DEFAULT_TOP_K,
                        help="initial D docs from the question (default: 3)")
    parser.add_argument("--top-k-dp",      type=int, default=DEFAULT_TOP_KDP,
                        help="NEW docs to fetch per gen-as-query round (default: 2)")
    parser.add_argument("--nprobe-low",    type=int, default=1,
                        help="(kept for CLI parity; gen-as-query retrieval uses nprobe_high)")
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

    print(f"Loading encoder: {EMBED_MODEL}")
    encoder = SentenceTransformer(EMBED_MODEL)

    model_path = args.model or MODEL_PATH
    print(f"Starting vLLM engine: {model_path.rstrip('/').split('/')[-1]}")
    os.environ["VLLM_USE_V1"] = "1"
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    # APC ON via injection-aware mode (same gating as eval_asqa). EITHER toggle
    # enables vLLM prefix caching.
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

    print("Loading ASQA dev...")
    ds = datasets.load_dataset("din0s/asqa", split="dev")
    examples = list(ds)[:args.max_examples]
    print(f"  {len(examples)} examples  method={args.method}  "
          f"top_k={args.top_k}  top_k_dp={args.top_k_dp}  nprobe_high={args.nprobe_high}")
    print(f"  genq_interval={args.genq_interval}  genq_window={args.genq_window}chars  "
          f"include_question={genq_include_q}  max_queries={args.genq_max_queries}")

    model_tag = model_path.rstrip("/").split("/")[-1].lower().replace(".", "_")
    out_path = (args.output or
                f"results/exp3_genq/{model_tag}/{args.method}"
                f"_k{args.top_k}_dp{args.top_k_dp}_np{args.nprobe_high}"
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
            question    = ex["ambiguous_question"]
            gold_titles = [wp["title"] for wp in ex["wikipages"]]
            annotations = ex["annotations"]
            qa_pairs    = ex["qa_pairs"]
            try:
                r = await eval_example(
                    i, question, gold_titles, annotations, qa_pairs,
                    engine, tokenizer, index, row_to_docid, text_map, encoder,
                    method=args.method, top_k=args.top_k, top_k_dp=args.top_k_dp,
                    nprobe_low=args.nprobe_low, nprobe_high=args.nprobe_high,
                    genq_interval=args.genq_interval, genq_window=args.genq_window,
                    genq_include_q=genq_include_q, genq_max_q=args.genq_max_queries,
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
                    rl  = mean([x.get("rouge_l")     for x in valid])
                    dis = mean([x.get("disambig")    for x in valid])
                    rd  = mean([x.get("recall_d")    for x in valid])
                    rdp = mean([x.get("recall_d_dp") for x in valid])
                    tqdm.write(f"  [{i+1}] ROUGE-L={rl:.3f} Disambig={dis:.3f} "
                               f"Recall@D={rd:.3f} Recall@D+D'={rdp:.3f}")

    asyncio.get_event_loop().run_until_complete(run_all())
    results = saver.finalize()
    print(f"\nSaved {len(results)} results → {out_path}")
    print_summary(results, args.method)


if __name__ == "__main__":
    main()
