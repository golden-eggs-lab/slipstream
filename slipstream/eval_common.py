"""
Shared generation, retrieval, and metric functions for RAG benchmarks.
Used by eval_full.py (MTRAG) and eval_hotpot.py (HotpotQA).
"""
import asyncio, hashlib, json, math, os, re, string, time, uuid
from pathlib import Path

import numpy as np
from rouge_score import rouge_scorer
from vllm import SamplingParams


# ── Resume-safe incremental output ────────────────────────────────────────────

class ResumableJSONL:
    """Save per-example results incrementally to JSONL with resume support.

    Behavior:
      - If output_path ends in .jsonl: each call to save() appends one line
        (flushed immediately, crash-safe). On launch, skip_count = current
        line count, so resumed runs continue from idx = skip_count.
      - Otherwise (legacy .json): accumulate in-memory list, dump on finalize().

    Used by all eval_*.py scripts to make the runner's checkpoint-resume work.
    """
    def __init__(self, path):
        self.path = Path(path)
        self.is_jsonl = str(path).endswith(".jsonl")
        self.skip_count = self._count_existing() if self.is_jsonl else 0
        self._results_list = []  # only used for non-JSONL legacy mode

    def _count_existing(self) -> int:
        if not self.path.exists():
            return 0
        with open(self.path) as f:
            return sum(1 for _ in f if _.strip())

    def should_skip(self, idx: int) -> bool:
        """True if this example index was already processed in a prior run."""
        return idx < self.skip_count

    def save(self, record: dict) -> None:
        """Persist one example's result. Crash-safe for JSONL (flushes)."""
        if self.is_jsonl:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str)
                        + "\n")
                f.flush()
                os.fsync(f.fileno())
        else:
            self._results_list.append(record)

    def current_results(self) -> list:
        """Return current results without side-effects (no disk write).
        For JSONL: read from disk. For legacy: return in-memory list."""
        if self.is_jsonl:
            results = []
            if self.path.exists():
                with open(self.path) as f:
                    for line in f:
                        if line.strip():
                            results.append(json.loads(line))
            return results
        else:
            return list(self._results_list)

    def finalize(self) -> list:
        """Return the full result list and write final state.
        For JSONL: reads from disk (already incrementally written).
        For legacy .json: dumps accumulated list and returns it."""
        if self.is_jsonl:
            return self.current_results()
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "w") as f:
                json.dump(self._results_list, f, default=str)
            return self._results_list


def _stable_cache_salt(docs_d, query: str) -> str:
    """Compose a stable, content-based cache_salt for injection-aware APC.

    When SKIPPAD_INJECTION_AWARE_APC=1, cross-request prefix sharing requires
    a salt that is identical for requests with the same context (same D docs
    + same query) and different for distinct contexts. UUID-per-request
    (current default-OFF behaviour) makes every salt unique, defeating APC.

    Salt covers: D doc_ids (order-independent) + query text. PAD slots are
    deregistered by the vLLM-side `_uncache_inject_blocks` hook, so D' doc_ids
    are NOT in the salt — text-only [sys][D] prefix shares across requests
    with same D set, and inject KV is correctly kept un-shared.
    """
    h = hashlib.sha256()
    for did in sorted({d.get("doc_id", "") for d in (docs_d or [])}):
        h.update(did.encode("utf-8"))
        h.update(b"\x00")
    h.update(b"|Q|")
    h.update((query or "").encode("utf-8"))
    return h.hexdigest()

# ── Constants ─────────────────────────────────────────────────────────────────

MODEL_PATH = (
    "/path/to/hf_cache/hub/"
    "models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/"
    "0e9e39f249a16976918f6564b8830bc894c89659"
)
EMBED_MODEL   = "BAAI/bge-large-en-v1.5"
MILVUS_URI    = "http://localhost:19530"
BLOCK_SIZE    = 16
MAX_D_PRIME   = int(os.environ.get("SKIPPAD_MAX_D_PRIME", 64))     # reserved PAD blocks for D'
MAX_TOKENS    = 200
STOP_STRINGS  = ["!!!!", "????"]   # prevent degenerate repetition after D' inject
TOP_K_D       = 1
TOP_K_D_PRIME = 3
RERANK_CAND_K = 50     # candidate pool for reranker

_scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

# ── Chat-template prompt helpers ───────────────────────────────────────────────

_RAG_SYSTEM  = ("You are a helpful assistant. "
                "Answer questions based on the provided documents. "
                "Always attempt to give a direct, concise answer even if the documents are incomplete.")
_RAG_Q_INFIX = ("\n\nAnswer the question based on the documents above.\n\n"
                "Question: {query}\nAnswer:")
_SENTINEL    = "<<<DOCS>>>"   # placeholder that won't appear in real text


USE_CHAT_TEMPLATE = True   # set False to replicate raw-prompt (no template) mode


def _split_rag_prompt(tokenizer, docs, query):
    """Return (ctx_ids, q_ids) split at the doc/question boundary.

    ctx_ids = template_prefix_tokens + doc_tokens
    q_ids   = q_text_tokens + generation_prompt_tokens

    Concatenate as  ctx_ids + PAD_tokens + q_ids  to build the full prompt.
    Splitting lets callers insert PAD between docs and the question.
    """
    ctx_text = "\n\n".join(
        f"Document {i+1}:\n{d['text']}" for i, d in enumerate(docs))

    if not USE_CHAT_TEMPLATE:
        # Raw prompt mode (no chat template, no system prompt)
        q_text = (f"Answer the question based on the documents.\n\n"
                  f"Question: {query}\nAnswer:")
        ctx_ids = tokenizer.encode(ctx_text, add_special_tokens=False)
        q_ids   = tokenizer.encode(q_text,   add_special_tokens=False)
        return ctx_ids, q_ids

    q_infix  = _RAG_Q_INFIX.format(query=query)

    template_str = tokenizer.apply_chat_template(
        [{"role": "system", "content": _RAG_SYSTEM},
         {"role": "user",   "content": _SENTINEL + q_infix}],
        add_generation_prompt=True, tokenize=False)

    pre, post = template_str.split(_SENTINEL)
    ctx_ids = (tokenizer.encode(pre,      add_special_tokens=False) +
               tokenizer.encode(ctx_text, add_special_tokens=False))
    q_ids   =  tokenizer.encode(post,     add_special_tokens=False)
    return ctx_ids, q_ids


def _split_rag_prompt_with_history(tokenizer, docs, query, history):
    """Multi-turn variant: include chat history before current docs+query.

    history: list of {"role": "user"|"assistant", "content": str} representing
             completed prior turns (NOT including the current user query).

    Same (ctx_ids, q_ids) contract as _split_rag_prompt — caller inserts PAD
    between ctx and q. ctx_ids contains [chat-template prefix + history +
    current turn's docs]; q_ids contains [current question + gen prompt].

    Cross-turn caching: same conversation_id → identical [sys] + identical
    [history] prefix → vLLM prefix cache hits on history portion. Current
    docs differ per turn (different retrieval), so cache breaks at docs.
    """
    ctx_text = "\n\n".join(
        f"Document {i+1}:\n{d['text']}" for i, d in enumerate(docs))

    if not USE_CHAT_TEMPLATE:
        # Raw multi-turn mode: linearize as plain text
        hist_text = "\n".join(
            f"{m['role'].capitalize()}: {m['content']}" for m in history)
        q_text = (f"{hist_text}\n\n"
                  f"Answer the question based on the documents.\n\n"
                  f"Question: {query}\nAnswer:")
        ctx_ids = tokenizer.encode(ctx_text, add_special_tokens=False)
        q_ids   = tokenizer.encode(q_text,   add_special_tokens=False)
        return ctx_ids, q_ids

    q_infix  = _RAG_Q_INFIX.format(query=query)
    messages = [{"role": "system", "content": _RAG_SYSTEM},
                *history,
                {"role": "user", "content": _SENTINEL + q_infix}]
    template_str = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False)

    pre, post = template_str.split(_SENTINEL)
    ctx_ids = (tokenizer.encode(pre,      add_special_tokens=False) +
               tokenizer.encode(ctx_text, add_special_tokens=False))
    q_ids   =  tokenizer.encode(post,     add_special_tokens=False)
    return ctx_ids, q_ids


# ── Retrieval helpers ─────────────────────────────────────────────────────────

def retrieve(mc, encoder, query, top_k, collection):
    emb = encoder.encode([query], normalize_embeddings=True)[0].tolist()
    results = mc.search(
        collection, data=[emb], limit=top_k,
        search_params={"metric_type": "COSINE"},
        output_fields=["doc_id", "text"],
    )
    return [{"doc_id": h["entity"]["doc_id"],
             "text":   h["entity"]["text"]} for h in results[0]]


def rerank(reranker, query, docs, top_n):
    """Rerank docs with cross-encoder, return top_n."""
    pairs = [[query, d["text"]] for d in docs]
    scores = reranker.predict(pairs, show_progress_bar=False)
    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [d for _, d in ranked[:top_n]]


# ── Retrieval metrics ─────────────────────────────────────────────────────────

def recall(retrieved_ids: list[str], gold_ids: list[str]) -> float:
    """Fraction of gold docs found in retrieved set."""
    if not gold_ids:
        return None
    hits = sum(1 for g in gold_ids if g in retrieved_ids)
    return hits / len(gold_ids)


def precision_at_k(retrieved_ids: list[str], gold_ids: list[str]) -> float | None:
    """Fraction of retrieved docs that are relevant."""
    if not retrieved_ids or not gold_ids:
        return None
    gold_set = set(gold_ids)
    return sum(1 for r in retrieved_ids if r in gold_set) / len(retrieved_ids)


def mrr(retrieved_ids: list[str], gold_ids: list[str]) -> float | None:
    """Reciprocal rank of first relevant document."""
    if not retrieved_ids or not gold_ids:
        return None
    gold_set = set(gold_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in gold_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], gold_ids: list[str]) -> float | None:
    """NDCG@k with binary relevance (all gold docs equally relevant)."""
    if not retrieved_ids or not gold_ids:
        return None
    gold_set = set(gold_ids)
    dcg  = sum(1.0 / math.log2(i + 2)
               for i, doc_id in enumerate(retrieved_ids) if doc_id in gold_set)
    ideal_hits = min(len(gold_set), len(retrieved_ids))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


# ── Quality metrics ───────────────────────────────────────────────────────────

def token_f1(pred: str, ref: str) -> float:
    pred_toks = set(pred.lower().split())
    ref_toks  = set(ref.lower().split())
    if not pred_toks or not ref_toks:
        return 0.0
    common = pred_toks & ref_toks
    if not common:
        return 0.0
    p = len(common) / len(pred_toks)
    r = len(common) / len(ref_toks)
    return 2 * p * r / (p + r)


def rouge_l(pred: str, ref: str) -> float:
    return _scorer.score(ref, pred)["rougeL"].fmeasure


def normalize_answer(s: str) -> str:
    """Lower, remove articles/punctuation/extra whitespace."""
    s = s.lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = ''.join(c for c in s if c not in string.punctuation)
    return ' '.join(s.split())


def exact_match(pred: str, gold: str) -> float:
    """EM with substring matching (consistent with em_against_any).
    For HotpotQA: LLM outputs full sentence, gold is short noun phrase.
    Strict pred==gold returns 0 even when the gold phrase appears verbatim
    in pred. Substring-direction match (gold in pred OR pred in gold) gives
    the standard HotpotQA-style EM."""
    np = normalize_answer(pred)
    ng = normalize_answer(gold)
    if not ng or not np:
        return 0.0
    return float(np == ng or ng in np or np in ng)


# ── Generation helpers ────────────────────────────────────────────────────────

async def run_baseline(engine, tokenizer, docs_d, query, t_user,
                       max_tokens=MAX_TOKENS, stop=None, split_fn=None,
                       cache_salt_override: str = None):
    """Baseline: just D text in prompt, no injection.

    cache_salt_override: when injection_aware_apc is ON, use this string as
        vLLM cache_salt (stable across same context). Used by multi-turn evals
        to share dialogue-id salt across all turns of same conversation.
    """
    if split_fn:
        ctx_ids, q_ids = split_fn(tokenizer, docs_d, query)
    else:
        ctx_ids, q_ids = _split_rag_prompt(tokenizer, docs_d, query)
    prompt_ids = ctx_ids + q_ids
    params = SamplingParams(max_tokens=max_tokens, temperature=0.0,
                            stop=stop if stop is not None else STOP_STRINGS,
                            logprobs=1)
    req_id = str(uuid.uuid4())

    t0 = time.perf_counter()
    t_first = None
    t_last  = None
    text = ""
    num_generated = 0
    token_logprobs = []
    prompt_dict = {"prompt_token_ids": prompt_ids}
    _apc_on = bool(int(os.environ.get("SKIPPAD_INJECTION_AWARE_APC", "0")))
    if _apc_on and cache_salt_override:
        prompt_dict["cache_salt"] = cache_salt_override
    async for out in engine.generate(
            prompt_dict, params, request_id=req_id):
        now = time.perf_counter()
        if t_first is None:
            t_first = now
        t_last = now
        text = out.outputs[0].text
        num_generated = len(out.outputs[0].token_ids) if out.outputs[0].token_ids else 0
        if out.outputs[0].logprobs:
            token_logprobs = []
            for lp_dict in out.outputs[0].logprobs:
                if lp_dict:
                    top = next(iter(lp_dict.values()))
                    token_logprobs.append(top.logprob if top else 0.0)
                else:
                    token_logprobs.append(0.0)

    ttft_ms      = (t_first - t0)      * 1000 if t_first else None
    user_ttft_ms = (t_first - t_user)  * 1000 if t_first else None
    decode_ms    = (t_last  - t_first) * 1000 if (t_first and t_last) else None
    total_ms     = (t_last  - t0)      * 1000 if t_last else None

    import math as _math
    ppl_all = None
    if token_logprobs:
        nll = [-lp for lp in token_logprobs]
        ppl_all = _math.exp(sum(nll) / len(nll)) if nll else None

    return text, {
        "ttft_ms":          ttft_ms,
        "user_ttft_ms":     user_ttft_ms,
        "decode_ms":        decode_ms,
        "total_gen_ms":     total_ms,
        "num_generated":    num_generated,
        "prompt_tokens":    len(prompt_ids),
        "ppl_all":          ppl_all,
        "token_logprobs":   token_logprobs,
    }


async def run_l4(engine, tokenizer, docs_d, query, docs_all_task, t_user,
                 max_d_prime=MAX_D_PRIME, max_tokens=MAX_TOKENS, stop=None):
    """Level 4: D text + PAD + Q, with concurrent D' online prefill."""
    pad_id = 0

    ctx_ids, q_ids = _split_rag_prompt(tokenizer, docs_d, query)
    d_blocks   = math.ceil(len(ctx_ids) / BLOCK_SIZE)
    pad_len    = max_d_prime * BLOCK_SIZE
    prompt_ids = ctx_ids + [pad_id] * pad_len + q_ids

    req_id     = str(uuid.uuid4())
    main_params = SamplingParams(
        max_tokens=max_tokens, temperature=0.0,
        stop=stop if stop is not None else STOP_STRINGS,
        extra_args={"_kv_d_prime_start_block": d_blocks,
                    "_kv_d_prime_num_blocks":  max_d_prime},
    )

    t0 = time.perf_counter()
    t_first        = None
    t_last_main    = None
    t_d_prime_done = None
    t_dp_retrieved = None
    d_prime_doc_ids = []
    text = ""
    num_generated = 0

    async def run_d_prime():
        nonlocal t_d_prime_done, d_prime_doc_ids, t_dp_retrieved
        docs_all = await docs_all_task
        t_dp_retrieved = time.perf_counter()
        docs_dp = docs_all[len(docs_d):]
        if not docs_dp:
            return
        d_prime_doc_ids = [d["doc_id"] for d in docs_dp]
        dp_text = "\n\n".join(
            f"Document {i+1}:\n{d['text']}" for i, d in enumerate(docs_dp))
        dp_ids  = tokenizer.encode(dp_text, add_special_tokens=False)
        dp_prompt = [pad_id] * (d_blocks * BLOCK_SIZE) + dp_ids
        dp_params = SamplingParams(
            max_tokens=1, temperature=0.0,
            extra_args={"_kv_target_req_id":  req_id,
                        "_d_prime_pad_blocks": d_blocks},
        )
        async for _ in engine.generate(
                {"prompt_token_ids": dp_prompt}, dp_params,
                request_id=str(uuid.uuid4())):
            pass
        t_d_prime_done = time.perf_counter()

    async def run_main():
        nonlocal text, t_first, t_last_main, num_generated
        async for out in engine.generate(
                {"prompt_token_ids": prompt_ids}, main_params,
                request_id=req_id):
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            t_last_main = now
            text = out.outputs[0].text
            num_generated = (len(out.outputs[0].token_ids)
                             if out.outputs[0].token_ids else 0)

    await asyncio.gather(run_main(), run_d_prime())

    ttft_ms      = (t_first     - t0)     * 1000 if t_first     else None
    user_ttft_ms = (t_first     - t_user) * 1000 if t_first     else None
    decode_ms    = (t_last_main - t_first) * 1000 if (t_first and t_last_main) else None
    total_ms     = (t_last_main - t0)     * 1000 if t_last_main else None
    dp_done_ms      = (t_d_prime_done - t0) * 1000 if t_d_prime_done else None
    dp_retrieved_ms = (t_dp_retrieved - t0) * 1000 if t_dp_retrieved else None

    inject_offset_ms = None
    frac_before      = None
    tokens_before    = None
    if dp_done_ms is not None and ttft_ms is not None:
        inject_offset_ms = dp_done_ms - ttft_ms
        inject_offset_ms = max(inject_offset_ms, 0.0)
        if decode_ms and decode_ms > 0:
            frac_before  = inject_offset_ms / decode_ms
            tokens_before = round(frac_before * num_generated)

    return text, d_prime_doc_ids, {
        "ttft_ms":                 ttft_ms,
        "user_ttft_ms":            user_ttft_ms,
        "decode_ms":               decode_ms,
        "total_gen_ms":            total_ms,
        "d_prime_done_ms":         dp_done_ms,
        "dp_retrieved_ms":         dp_retrieved_ms,
        "inject_offset_ms":        inject_offset_ms,
        "frac_decode_before_inject": frac_before,
        "tokens_before_inject":    tokens_before,
        "num_generated":           num_generated,
        "prompt_tokens":           len(prompt_ids),
    }


async def run_masked_pad(engine, tokenizer, docs_d, query, docs_all_task, t_user,
                         max_d_prime=MAX_D_PRIME, max_tokens=MAX_TOKENS, stop=None,
                         dp_steering: str = "", no_q_reprefill: bool = False,
                         no_d_prime: bool = False, dp_real_prefix: bool = False,
                         gpre_alpha: float = None, split_fn=None,
                         inject_after_tokens: int = None,
                         eos_event=None,
                         eos_consecutive_req: int = 1,
                         eos_state: dict = None):
    """SkipPAD+mask: PAD tokens skipped from prefill and masked from attention.
    D' injection unmasks filled blocks; unfilled PAD stays masked.
    After D' injection, Q re-prefill ([D+D'+Q]) updates Q's KV so it attends D'.
    If gpre_alpha is set (0-1), G_pre tokens' KV is scaled by alpha after injection.
    alpha=0 → hard mask (zero), 0<alpha<1 → soft scale.
    If inject_after_tokens is set, D' injection waits until main has generated
    at least N tokens (deterministic, no timing noise).
    If eos_event (asyncio.Event) is supplied, set it when EOS token first
    enters the model's top-K candidate set for `eos_consecutive_req` consecutive
    steps. Caller can race docs_all_task against this event for adaptive
    streaming-retrieve truncation (Branch ③).
    If eos_state (dict) is supplied, it is updated with the latest EOS prob
    estimate and current decode step; caller can read this at eos_event fire
    time to decide truncate-vs-skip (Branch ③')."""
    pad_id = 0

    if split_fn:
        ctx_ids, q_ids = split_fn(tokenizer, docs_d, query)
    else:
        ctx_ids, q_ids = _split_rag_prompt(tokenizer, docs_d, query)
    d_blocks   = math.ceil(len(ctx_ids) / BLOCK_SIZE)
    # Block-align PAD start so block table rearrangement works correctly.
    pad_start  = d_blocks * BLOCK_SIZE
    fill       = pad_start - len(ctx_ids)
    pad_len    = max_d_prime * BLOCK_SIZE
    prompt_ids = ctx_ids + [pad_id] * (fill + pad_len) + q_ids

    # EOS prob capture (Llama-3.1-8B-Instruct: 128001=eot, 128009=eot_id chat stop).
    capture_eos = bool(int(os.environ.get("SKIPPAD_CAPTURE_EOS_LOGPROBS", "0")))
    EOS_TOKEN_IDS = (128001, 128009)
    # If eos_event is requested (Branch ③ truncation), need top-K logprobs to
    # detect EOS-in-top-K event. Force capture path on.
    need_top_k_logprobs = capture_eos or (eos_event is not None)

    req_id     = str(uuid.uuid4())
    main_params = SamplingParams(
        max_tokens=max_tokens, temperature=0.0,
        stop=stop if stop is not None else STOP_STRINGS,
        logprobs=20 if need_top_k_logprobs else 1,
        extra_args={
            "_kv_d_prime_start_block":  d_blocks,
            "_kv_d_prime_num_blocks":   max_d_prime,
            "_kv_skip_pad_start":       pad_start,
            "_kv_skip_pad_len":         pad_len,
            # Q inplace reprefill: after D' block-remap, engine re-prefills
            # these Q tokens using main's block table (correct RoPE + context).
            **({} if no_q_reprefill else
               {"_kv_q_reprefill_ids": q_ids}),
            # G_pre KV scaling: scale stale KV of pre-injection decode tokens.
            **({"_kv_gpre_alpha": gpre_alpha} if gpre_alpha is not None else {}),
        },
    )

    t0 = time.perf_counter()
    t_first        = None
    t_last_main    = None
    t_d_prime_done = None
    t_dp_retrieved = None
    t_q_reprefill_done = None
    d_prime_doc_ids = []
    text = ""
    num_generated = 0
    token_logprobs = []          # per-token log-prob for perplexity
    eos_logprobs   = []          # per-token max EOS-id logprob (None if not in top-N)
    eos_consec_count = 0         # consecutive top-K steps where EOS appears
    eos_event_fired_at_step = None

    async def run_d_prime_and_q_reprefill():
        nonlocal t_d_prime_done, d_prime_doc_ids, t_dp_retrieved, t_q_reprefill_done
        docs_all = await docs_all_task
        t_dp_retrieved = time.perf_counter()
        docs_dp = docs_all[len(docs_d):]
        if not docs_dp:
            return
        d_prime_doc_ids = [d["doc_id"] for d in docs_dp]
        dp_text = "\n\n".join(
            f"Document {i+1}:\n{d['text']}" for i, d in enumerate(docs_dp))
        if dp_steering:
            dp_text = dp_steering + "\n\n" + dp_text
        dp_ids  = tokenizer.encode(dp_text, add_special_tokens=False)

        # D' prefill-only request: engine block-remaps D' into main's PAD,
        # then automatically triggers Q inplace reprefill (registered above).
        if dp_real_prefix:
            # Use real D content as D' prefix (instead of PAD tokens)
            # so D' attends to actual D during its prefill.
            dp_prefix = ctx_ids + [pad_id] * fill
        else:
            dp_prefix = [pad_id] * (d_blocks * BLOCK_SIZE)
        dp_prompt = dp_prefix + dp_ids
        dp_params = SamplingParams(
            max_tokens=1, temperature=0.0,
            extra_args={"_kv_target_req_id":  req_id,
                        "_d_prime_pad_blocks": d_blocks},
        )
        async for _ in engine.generate(
                {"prompt_token_ids": dp_prompt}, dp_params,
                request_id=str(uuid.uuid4())):
            pass
        t_d_prime_done = time.perf_counter()
        t_q_reprefill_done = t_d_prime_done  # inplace: happens same GPU step

    async def run_main():
        nonlocal text, t_first, t_last_main, num_generated, token_logprobs, eos_logprobs
        nonlocal eos_consec_count, eos_event_fired_at_step
        dp_task = None  # background task for D' injection
        async for out in engine.generate(
                {"prompt_token_ids": prompt_ids}, main_params,
                request_id=req_id):
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            t_last_main = now
            text = out.outputs[0].text
            num_generated = (len(out.outputs[0].token_ids)
                             if out.outputs[0].token_ids else 0)
            # Token-count gate: launch D' injection as background task
            if inject_after_tokens is not None and inject_after_tokens > 0 and dp_task is None and num_generated >= inject_after_tokens:
                dp_task = asyncio.create_task(run_d_prime_and_q_reprefill())
            # Collect per-token logprobs (cumulative from vLLM)
            if out.outputs[0].logprobs:
                token_logprobs = []
                eos_logprobs   = []
                for lp_dict in out.outputs[0].logprobs:
                    if lp_dict:
                        top = next(iter(lp_dict.values()))
                        token_logprobs.append(top.logprob if top else 0.0)
                        if capture_eos:
                            best_eos = None
                            for eid in EOS_TOKEN_IDS:
                                if eid in lp_dict:
                                    lp = lp_dict[eid].logprob
                                    if best_eos is None or lp > best_eos:
                                        best_eos = lp
                            eos_logprobs.append(best_eos)  # None if EOS not in top-N
                    else:
                        token_logprobs.append(0.0)
                        if capture_eos:
                            eos_logprobs.append(None)
                # EOS-event observer (Branch ③ truncation trigger). Fires when
                # EOS token appears in vLLM's top-K (default 20) candidate set
                # for `eos_consecutive_req` consecutive steps. Also exposes the
                # latest EOS prob via `eos_state` for Branch ③' SKIP decision.
                if eos_event is not None or eos_state is not None:
                    last_lp_dict = out.outputs[0].logprobs[-1] if out.outputs[0].logprobs else None
                    eos_in_topk = (last_lp_dict is not None and
                                   any(eid in last_lp_dict for eid in EOS_TOKEN_IDS))
                    if eos_in_topk:
                        # Best (max) EOS-id logprob at this step
                        best_eos = max(
                            (last_lp_dict[eid].logprob for eid in EOS_TOKEN_IDS
                             if eid in last_lp_dict), default=-float("inf"))
                        if eos_state is not None:
                            eos_state["current_eos_prob"] = math.exp(best_eos) if best_eos > -float("inf") else 0.0
                            eos_state["current_step"] = num_generated
                        eos_consec_count += 1
                        if (eos_event is not None and not eos_event.is_set()
                                and eos_consec_count >= eos_consecutive_req):
                            eos_event_fired_at_step = num_generated
                            eos_event.set()
                    else:
                        if eos_state is not None:
                            eos_state["current_eos_prob"] = 0.0
                        eos_consec_count = 0
        # Ensure D' task completes after main finishes
        if dp_task is not None:
            await dp_task

    if no_d_prime:
        await run_main()
    elif inject_after_tokens is not None and inject_after_tokens > 0:
        # Token-count mode: D' injection is triggered from inside run_main
        # (avoids concurrent coroutine that blocks vLLM output delivery)
        await run_main()
    elif inject_after_tokens == 0:
        # iat=0: inject D' immediately (concurrent with main, same as default)
        await asyncio.gather(run_main(), run_d_prime_and_q_reprefill())
    else:
        await asyncio.gather(run_main(), run_d_prime_and_q_reprefill())

    ttft_ms      = (t_first     - t0)     * 1000 if t_first     else None
    user_ttft_ms = (t_first     - t_user) * 1000 if t_first     else None
    decode_ms    = (t_last_main - t_first) * 1000 if (t_first and t_last_main) else None
    total_ms     = (t_last_main - t0)     * 1000 if t_last_main else None
    dp_done_ms      = (t_d_prime_done     - t0) * 1000 if t_d_prime_done     else None
    dp_retrieved_ms = (t_dp_retrieved     - t0) * 1000 if t_dp_retrieved     else None
    qr_done_ms      = (t_q_reprefill_done - t0) * 1000 if t_q_reprefill_done else None

    inject_offset_ms = None
    frac_before      = None
    tokens_before    = None
    if dp_done_ms is not None and ttft_ms is not None:
        inject_offset_ms = max(dp_done_ms - ttft_ms, 0.0)
        if decode_ms and decode_ms > 0:
            frac_before   = inject_offset_ms / decode_ms
            tokens_before = round(frac_before * num_generated)

    # ── Perplexity from logprobs ──
    import math as _math
    ppl_all = ppl_pre = ppl_post = None
    if token_logprobs:
        nll = [-lp for lp in token_logprobs]
        ppl_all = _math.exp(sum(nll) / len(nll)) if nll else None
        tb = tokens_before or 0
        if tb > 0 and tb < len(nll):
            ppl_pre  = _math.exp(sum(nll[:tb]) / tb)
            ppl_post = _math.exp(sum(nll[tb:]) / (len(nll) - tb))

    return text, d_prime_doc_ids, {
        "ttft_ms":                   ttft_ms,
        "user_ttft_ms":              user_ttft_ms,
        "decode_ms":                 decode_ms,
        "total_gen_ms":              total_ms,
        "d_prime_done_ms":           dp_done_ms,
        "dp_retrieved_ms":           dp_retrieved_ms,
        "q_reprefill_done_ms":       qr_done_ms,
        "inject_offset_ms":          inject_offset_ms,
        "frac_decode_before_inject": frac_before,
        "tokens_before_inject":      tokens_before,
        "num_generated":             num_generated,
        "prompt_tokens":             len(prompt_ids),
        "ppl_all":                   ppl_all,
        "ppl_pre_inject":            ppl_pre,
        "ppl_post_inject":           ppl_post,
        "token_logprobs":            token_logprobs,
        "eos_logprobs":              eos_logprobs if capture_eos else None,
        "eos_event_fired_at_step":   eos_event_fired_at_step,
    }


async def run_masked_pad_incremental(
        engine, tokenizer, docs_d, query, docs_all_task, t_user,
        max_d_prime=MAX_D_PRIME, max_tokens=MAX_TOKENS, stop=None,
        split_fn=None, do_qr: bool = True, docs_per_chunk: int = 1):
    """SkipPAD+mask with incremental D' injection: each D' doc is prefilled
    and injected as a separate chunk, overlapping with decode.  Decode tokens
    start attending to each chunk as soon as its KV is written, giving a
    natural gradual-injection effect with minimal TBI.

    Requires SKIPPAD_INCREMENTAL_INJECT=1 env var on the vLLM side.

    Args:
        do_qr: If True, register Q re-prefill on the main request.  QR fires
            on EACH block remap (each doc injection), so Q's KV is updated
            incrementally: after doc 1 Q sees D+doc1, after doc 2 Q sees
            D+doc1+doc2, etc.  The QR is batched with the next D' chunk's
            prefill via continuous batching, so it adds near-zero latency.
            Set False to skip QR entirely.
    """
    pad_id = 0

    if split_fn:
        ctx_ids, q_ids = split_fn(tokenizer, docs_d, query)
    else:
        ctx_ids, q_ids = _split_rag_prompt(tokenizer, docs_d, query)
    d_blocks   = math.ceil(len(ctx_ids) / BLOCK_SIZE)
    pad_start  = d_blocks * BLOCK_SIZE
    fill       = pad_start - len(ctx_ids)
    pad_len    = max_d_prime * BLOCK_SIZE
    prompt_ids = ctx_ids + [pad_id] * (fill + pad_len) + q_ids

    req_id     = str(uuid.uuid4())
    main_params = SamplingParams(
        max_tokens=max_tokens, temperature=0.0,
        stop=stop if stop is not None else STOP_STRINGS,
        logprobs=1,
        extra_args={
            "_kv_d_prime_start_block":  d_blocks,
            "_kv_d_prime_num_blocks":   max_d_prime,
            "_kv_skip_pad_start":       pad_start,
            "_kv_skip_pad_len":         pad_len,
            # Only register QR if requested.  For incremental mode without QR,
            # omit so that block remaps don't trigger QR.
            **({} if not do_qr else
               {"_kv_q_reprefill_ids": q_ids}),
        },
    )

    t0 = time.perf_counter()
    t_first        = None
    t_last_main    = None
    t_dp_retrieved = None
    t_first_inject = None   # when first chunk is injected
    t_all_inject   = None   # when last chunk is injected
    t_q_reprefill_done = None
    d_prime_doc_ids = []
    text = ""
    num_generated = 0
    token_logprobs = []
    chunks_injected = 0

    async def inject_docs_incrementally():
        """Send D' docs as prefill requests, docs_per_chunk docs at a time."""
        nonlocal t_dp_retrieved, t_first_inject, t_all_inject
        nonlocal d_prime_doc_ids, chunks_injected, t_q_reprefill_done

        docs_all = await docs_all_task
        t_dp_retrieved = time.perf_counter()
        docs_dp = docs_all[len(docs_d):]
        if not docs_dp:
            return
        d_prime_doc_ids = [d["doc_id"] for d in docs_dp]

        dp_prefix = [pad_id] * (d_blocks * BLOCK_SIZE)

        # Group docs into chunks of docs_per_chunk.
        for chunk_start in range(0, len(docs_dp), docs_per_chunk):
            chunk_docs = docs_dp[chunk_start:chunk_start + docs_per_chunk]
            # Build text for all docs in this chunk.
            chunk_parts = []
            for j, doc in enumerate(chunk_docs):
                doc_i = chunk_start + j
                doc_text = f"Document {doc_i + 1}:\n{doc['text']}"
                chunk_parts.append(doc_text)
            chunk_text = "\n\n".join(chunk_parts)
            # Add separator after this chunk if not the last chunk.
            if chunk_start + docs_per_chunk < len(docs_dp):
                chunk_text += "\n\n"
            chunk_ids = tokenizer.encode(chunk_text, add_special_tokens=False)
            dp_prompt = dp_prefix + chunk_ids
            n_tok = len(chunk_ids)
            tail = n_tok % BLOCK_SIZE
            print(f"[incr-chunk] chunk_idx={chunk_start // docs_per_chunk} "
                  f"n_docs={len(chunk_docs)} tokens={n_tok} "
                  f"blocks={(n_tok + BLOCK_SIZE - 1) // BLOCK_SIZE} "
                  f"tail_slots_unused={(BLOCK_SIZE - tail) % BLOCK_SIZE}",
                  flush=True)

            dp_params = SamplingParams(
                max_tokens=1, temperature=0.0,
                extra_args={"_kv_target_req_id":  req_id,
                            "_d_prime_pad_blocks": d_blocks},
            )
            async for _ in engine.generate(
                    {"prompt_token_ids": dp_prompt}, dp_params,
                    request_id=str(uuid.uuid4())):
                pass

            now = time.perf_counter()
            chunks_injected += 1
            if t_first_inject is None:
                t_first_inject = now

            # Extend prefix for next chunk.
            dp_prefix = dp_prefix + chunk_ids

        t_all_inject = time.perf_counter()
        t_q_reprefill_done = t_all_inject  # QR happens with last remap if enabled

    async def run_main():
        nonlocal text, t_first, t_last_main, num_generated, token_logprobs
        async for out in engine.generate(
                {"prompt_token_ids": prompt_ids}, main_params,
                request_id=req_id):
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            t_last_main = now
            text = out.outputs[0].text
            num_generated = (len(out.outputs[0].token_ids)
                             if out.outputs[0].token_ids else 0)
            if out.outputs[0].logprobs:
                token_logprobs = []
                for lp_dict in out.outputs[0].logprobs:
                    if lp_dict:
                        top = next(iter(lp_dict.values()))
                        token_logprobs.append(top.logprob if top else 0.0)
                    else:
                        token_logprobs.append(0.0)

    await asyncio.gather(run_main(), inject_docs_incrementally())

    ttft_ms      = (t_first     - t0)     * 1000 if t_first     else None
    user_ttft_ms = (t_first     - t_user) * 1000 if t_first     else None
    decode_ms    = (t_last_main - t_first) * 1000 if (t_first and t_last_main) else None
    total_ms     = (t_last_main - t0)     * 1000 if t_last_main else None
    dp_retrieved_ms  = (t_dp_retrieved  - t0) * 1000 if t_dp_retrieved  else None
    first_inject_ms  = (t_first_inject  - t0) * 1000 if t_first_inject  else None
    all_inject_ms    = (t_all_inject    - t0) * 1000 if t_all_inject    else None
    qr_done_ms       = (t_q_reprefill_done - t0) * 1000 if t_q_reprefill_done else None

    # TBI: tokens before first inject (when first chunk becomes visible)
    inject_offset_ms = None
    frac_before      = None
    tokens_before    = None
    if first_inject_ms is not None and ttft_ms is not None:
        inject_offset_ms = max(first_inject_ms - ttft_ms, 0.0)
        if decode_ms and decode_ms > 0:
            frac_before   = inject_offset_ms / decode_ms
            tokens_before = round(frac_before * num_generated)

    # Also compute TBI for "all injected"
    all_inject_offset_ms = None
    tokens_before_all    = None
    if all_inject_ms is not None and ttft_ms is not None:
        all_inject_offset_ms = max(all_inject_ms - ttft_ms, 0.0)
        if decode_ms and decode_ms > 0:
            tokens_before_all = round(
                all_inject_offset_ms / decode_ms * num_generated)

    # Perplexity
    import math as _math
    ppl_all = ppl_pre = ppl_post = None
    if token_logprobs:
        nll = [-lp for lp in token_logprobs]
        ppl_all = _math.exp(sum(nll) / len(nll)) if nll else None
        tb = tokens_before or 0
        if tb > 0 and tb < len(nll):
            ppl_pre  = _math.exp(sum(nll[:tb]) / tb)
            ppl_post = _math.exp(sum(nll[tb:]) / (len(nll) - tb))

    return text, d_prime_doc_ids, {
        "ttft_ms":                      ttft_ms,
        "user_ttft_ms":                 user_ttft_ms,
        "decode_ms":                    decode_ms,
        "total_gen_ms":                 total_ms,
        "d_prime_done_ms":              all_inject_ms and (all_inject_ms - t0) * 1000,
        "dp_retrieved_ms":              dp_retrieved_ms,
        "q_reprefill_done_ms":          qr_done_ms,
        "first_inject_ms":              first_inject_ms and (first_inject_ms - t0) * 1000,
        "all_inject_ms":                all_inject_ms and (all_inject_ms - t0) * 1000,
        "inject_offset_ms":             inject_offset_ms,
        "all_inject_offset_ms":         all_inject_offset_ms,
        "frac_decode_before_inject":    frac_before,
        "tokens_before_inject":         tokens_before,
        "tokens_before_all_inject":     tokens_before_all,
        "chunks_injected":              chunks_injected,
        "num_generated":                num_generated,
        "prompt_tokens":                len(prompt_ids),
        "ppl_all":                      ppl_all,
        "ppl_pre_inject":               ppl_pre,
        "ppl_post_inject":              ppl_post,
        "token_logprobs":               token_logprobs,
    }


async def run_masked_pad_streaming_inject(
        engine, tokenizer, docs_d, query, docs_chunk_gen, t_user,
        max_d_prime=MAX_D_PRIME, max_tokens=MAX_TOKENS, stop=None,
        split_fn=None, do_qr: bool = True, streaming_diag: dict = None,
        cache_salt_override: str = None, gen_text_holder: dict = None):
    # [★ADOPTED] This IS Slipstream's periodic-injection consumer (paper §4.3): it lays out
    # [D][PAD][Q] and emits D' in periodic chunks mid-decode — the "ours" run path.
    if int(os.environ.get("SKIPPAD_NO_Q_REPREFILL", "0")):
        do_qr = False          # [⊘ABLATION] wo_attn (Exp 10, "w/o integ") disables Q re-prefill — one prong of ablating mid-decode context integration. Default OFF.
    # Two independent toggles for prefix caching (default OFF on both →
    # bit-identical to historical behavior):
    #
    # SKIPPAD_PREFIX_CACHE_FIX: enables vLLM enable_prefix_caching + tags
    #   each request with cache_salt=req_id (UUID-unique). The block_pool
    #   `assert blk.block_hash is None` (block_pool.py:223) that caused
    #   EngineDeadError on older vLLM has been fixed in 0.11.0 — but with
    #   per-request cache_salt every lookup misses, so 0 cross-request gain.
    #
    # SKIPPAD_INJECTION_AWARE_APC (Option B): enables vLLM prefix_caching +
    #   uses STABLE doc-set-based cache_salt so cross-request text-prefix
    #   lookup can hit. PAD blocks are deregistered after D' inject in
    #   vllm/v1/engine/core.py:_uncache_inject_blocks (gated on same env
    #   var), so they cannot falsely satisfy a future request's [pad]*N
    #   lookup with stale D' KV. Cross-turn / cross-request [sys][D] prefix
    #   sharing equivalent to vanilla prefix_caching.
    _use_prefix_cache_fix = bool(int(os.environ.get("SKIPPAD_PREFIX_CACHE_FIX", "0")))
    _injection_aware_apc = bool(int(os.environ.get("SKIPPAD_INJECTION_AWARE_APC", "0")))
    """Streaming retrieve + streaming inject (Branch ④ prototype).

    Architecture: retrieve runs as PRODUCER (asyncio.to_thread, doesn't block
    event loop), pushing chunks into an asyncio.Queue. Inject runs as CONSUMER,
    awaiting engine.generate per chunk (sequential for KV correctness — each
    chunk's shadow prompt cumulatively contains all prior chunks' tokens, so
    later chunks overwrite earlier KV; out-of-order would corrupt KV state).

    During GPU await on a shadow chunk, the producer's CPU retrieve continues
    in the background, so the next chunk is typically ready by the time the
    consumer pulls from the queue. No retrieve↔inject blocking.

    docs_chunk_gen: async generator yielding lists of new docs (per chunk).
                    Caller's responsibility to handle dedup + stable_window stop.

    Requires SKIPPAD_INCREMENTAL_INJECT=1 env var on vLLM side.
    """
    if os.environ.get("SKIPPAD_UTIL_SAMPLE") == "1":   # measurement only (Experiment 17): start the sampler before the window
        from util_sampler import get_sampler
        get_sampler()
    pad_id = 0

    if split_fn:
        ctx_ids, q_ids = split_fn(tokenizer, docs_d, query)
    else:
        ctx_ids, q_ids = _split_rag_prompt(tokenizer, docs_d, query)
    d_blocks   = math.ceil(len(ctx_ids) / BLOCK_SIZE)
    pad_start  = d_blocks * BLOCK_SIZE
    fill       = pad_start - len(ctx_ids)
    pad_len    = max_d_prime * BLOCK_SIZE
    prompt_ids = ctx_ids + [pad_id] * (fill + pad_len) + q_ids

    req_id     = str(uuid.uuid4())
    # cache_salt selection priority (when injection_aware_apc is ON):
    #   1. cache_salt_override (caller-supplied, e.g. dialogue_id for multi-turn
    #      so all turns of same conv share a salt → cross-turn cache hit)
    #   2. _stable_cache_salt(docs_d, query) — single-turn default, stable per
    #      (D-set, query) so same example retried hits cache
    # When OFF: cache_salt = req_id (unique per request) — no cross-req hits.
    if _injection_aware_apc:
        if cache_salt_override is not None:
            _cache_salt = cache_salt_override
        elif bool(int(os.environ.get("SKIPPAD_HISTORY_CACHE_FIX", "0"))):
            # ⚠️ HANGS — DO NOT ENABLE. Intent: use None salt (pure token-hash) so the
            # growing [sys][history] prefix hashes identically across turns → cross-turn
            # cache HIT (like the static/piperag path), instead of the per-turn
            # _stable_cache_salt that poisons that hash and forces history re-prefill.
            # BUT cross-turn cache HITS conflict with the Branch ④ shadow pipeline →
            # engine stalls ("QReprefill req not in batch", GPU 0% util) on the first
            # cross-turn-hit turn (verified 2026-06-29, stuck at 1/50). Kept flag-gated
            # default-OFF purely as documentation. Proper fix = injection-aware APC
            # re-hash (re-hash inject blocks by doc_id) so caching works WITHOUT the hang.
            _cache_salt = None
        else:
            _cache_salt = _stable_cache_salt(docs_d, query)
    else:
        _cache_salt = req_id
    main_params = SamplingParams(
        max_tokens=max_tokens, temperature=0.0,
        stop=stop if stop is not None else STOP_STRINGS,
        logprobs=1,
        extra_args={
            "_kv_d_prime_start_block":  d_blocks,
            "_kv_d_prime_num_blocks":   max_d_prime,
            "_kv_skip_pad_start":       pad_start,
            "_kv_skip_pad_len":         pad_len,
            **({} if not do_qr else {"_kv_q_reprefill_ids": q_ids}),
        },
    )

    t0 = time.perf_counter()
    t_first        = None
    t_last_main    = None
    t_first_inject = None
    t_all_inject   = None
    t_q_reprefill_done = None
    d_prime_doc_ids = []
    text = ""
    num_generated = 0
    token_logprobs = []
    chunks_injected = 0
    # Per-chunk telemetry (filled inside inject_consumer).
    chunk_log: list[dict] = []

    # Queue decouples producer (retrieve CPU) from consumer (inject GPU await).
    # Producer fills queue as fast as retrieve completes; consumer awaits per
    # chunk's GPU prefill; retrieve continues during GPU await.
    chunk_queue: asyncio.Queue = asyncio.Queue()
    _SENTINEL = object()

    async def retrieve_producer():
        """Drain docs_chunk_gen, push new docs into queue."""
        try:
            async for new_docs in docs_chunk_gen:
                if new_docs:
                    await chunk_queue.put(new_docs)
        finally:
            await chunk_queue.put(_SENTINEL)

    async def inject_consumer():
        """Pull chunks from queue, sequentially fire shadow + await GPU prefill.

        Sequential await is REQUIRED for KV correctness — each chunk's shadow
        prompt has growing prefix (chunk1 + chunk2 + ...) and writes cumulative
        KV starting at PAD slot d_blocks. Concurrent chunks would race-write
        the same slots. While GPU is busy on chunk N, producer streams ahead
        and queue fills; consumer never blocks producer.
        """
        nonlocal t_first_inject, t_all_inject, d_prime_doc_ids
        nonlocal chunks_injected, t_q_reprefill_done

        dp_prefix = [pad_id] * (d_blocks * BLOCK_SIZE)
        chunk_idx = 0
        while True:
            new_docs = await chunk_queue.get()
            if new_docs is _SENTINEL:
                break
            d_prime_doc_ids.extend(d["doc_id"] for d in new_docs)
            # D' inject format. Default = "Document N:" (matches the main SkipPAD split_fn
            # where BOTH D and D' use "Document N:"). SKIPPAD_DPRIME_NAIVE_FORMAT=1 → plain
            # concat of raw chunk text (no numbered markers), for callers whose PREFILLED
            # context uses a different format (e.g. GraphRAG/KG2RAG seed = "Context
            # information is below.\n{naive chunks}") — avoids a mid-generation format flip.
            if os.environ.get("SKIPPAD_DPRIME_NAIVE_FORMAT") == "1":
                chunk_text = "".join(d["text"] for d in new_docs)
            else:
                chunk_text = "\n\n".join(
                    f"Document {chunk_idx*100 + j + 1}:\n{d['text']}"
                    for j, d in enumerate(new_docs))
            chunk_ids = tokenizer.encode(chunk_text, add_special_tokens=False)
            dp_prompt = dp_prefix + chunk_ids

            dp_params = SamplingParams(
                max_tokens=1, temperature=0.0,
                extra_args={"_kv_target_req_id":  req_id,
                            "_d_prime_pad_blocks": d_blocks},
            )
            dp_prompt_dict = {"prompt_token_ids": dp_prompt}
            if _use_prefix_cache_fix or _injection_aware_apc:
                dp_prompt_dict["cache_salt"] = _cache_salt
            t_chunk_start = time.perf_counter()
            async for _ in engine.generate(
                    dp_prompt_dict, dp_params,
                    request_id=str(uuid.uuid4())):
                pass

            now = time.perf_counter()
            chunks_injected += 1
            if t_first_inject is None:
                t_first_inject = now

            chunk_log.append({
                "idx":            chunk_idx,
                "n_docs":         len(new_docs),
                "doc_ids":        [d["doc_id"] for d in new_docs],
                "n_new_tokens":   len(chunk_ids),
                "cumulative_tokens": len(dp_prompt),
                "prefill_ms":     (now - t_chunk_start) * 1000.0,
                "rel_t0_ms":      (now - t0) * 1000.0,
            })

            dp_prefix = dp_prefix + chunk_ids
            chunk_idx += 1

        t_all_inject = time.perf_counter()
        t_q_reprefill_done = t_all_inject

    async def run_main():
        nonlocal text, t_first, t_last_main, num_generated, token_logprobs
        main_prompt_dict = {"prompt_token_ids": prompt_ids}
        if _use_prefix_cache_fix or _injection_aware_apc:
            main_prompt_dict["cache_salt"] = _cache_salt
        async for out in engine.generate(
                main_prompt_dict, main_params,
                request_id=req_id):
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            t_last_main = now
            text = out.outputs[0].text
            # Generation-as-query: expose generated-so-far to the retrieve
            # producer so it can re-query with the model's own output. Inert when
            # gen_text_holder is None (all existing callers) → no behavior change.
            if gen_text_holder is not None:
                gen_text_holder["text"] = text
                gen_text_holder["n"] = (len(out.outputs[0].token_ids)
                                        if out.outputs[0].token_ids else 0)
            num_generated = (len(out.outputs[0].token_ids)
                             if out.outputs[0].token_ids else 0)
            if out.outputs[0].logprobs:
                token_logprobs = []
                for lp_dict in out.outputs[0].logprobs:
                    if lp_dict:
                        top = next(iter(lp_dict.values()))
                        token_logprobs.append(top.logprob if top else 0.0)
                    else:
                        token_logprobs.append(0.0)

    await asyncio.gather(run_main(), retrieve_producer(), inject_consumer())

    ttft_ms      = (t_first - t0) * 1000 if t_first else None
    user_ttft_ms = (t_first - t_user) * 1000 if t_first else None
    decode_ms    = (t_last_main - t_first) * 1000 if (t_first and t_last_main) else None
    total_ms     = (t_last_main - t0) * 1000 if t_last_main else None
    first_inject_ms = (t_first_inject - t0) * 1000 if t_first_inject else None
    all_inject_ms   = (t_all_inject - t0) * 1000 if t_all_inject else None

    inject_offset_ms = None
    tokens_before = None
    if first_inject_ms is not None and ttft_ms is not None:
        inject_offset_ms = max(first_inject_ms - ttft_ms, 0.0)
        if decode_ms and decode_ms > 0:
            tokens_before = round(inject_offset_ms / decode_ms * num_generated)

    if streaming_diag is not None:
        streaming_diag["chunk_log"] = chunk_log

    # Measurement only, not part of the method (Experiment 17, CPU-GPU utilization;
    # SKIPPAD_UTIL_SAMPLE=1, default off): hardware CPU / GPU utilization over the
    # generation window, see util_sampler.py.
    util = {}
    if os.environ.get("SKIPPAD_UTIL_SAMPLE") == "1" and t_last_main:
        from util_sampler import get_sampler
        util = get_sampler().window(t0, t_last_main)

    return text, d_prime_doc_ids, {
        "ttft_ms":                  ttft_ms,
        "user_ttft_ms":             user_ttft_ms,
        "decode_ms":                decode_ms,
        "total_gen_ms":             total_ms,
        "first_inject_ms":          first_inject_ms,
        "all_inject_ms":            all_inject_ms,
        "inject_offset_ms":         inject_offset_ms,
        "tokens_before_inject":     tokens_before,
        "chunks_injected":          chunks_injected,
        "num_generated":            num_generated,
        "prompt_tokens":            len(prompt_ids),
        "token_logprobs":           token_logprobs,
        "chunk_log":                chunk_log,
        **util,
    }


async def run_static_rag(engine, tokenizer, docs_all, query, t_user,
                         max_tokens=MAX_TOKENS, stop=None, split_fn=None,
                         cache_salt_override: str = None):
    """Static RAG: all docs retrieved upfront, no PAD.

    cache_salt_override: see run_baseline.
    """
    if split_fn:
        ctx_ids, q_ids = split_fn(tokenizer, docs_all, query)
    else:
        ctx_ids, q_ids = _split_rag_prompt(tokenizer, docs_all, query)
    prompt_ids = ctx_ids + q_ids
    params = SamplingParams(max_tokens=max_tokens, temperature=0.0,
                            stop=stop if stop is not None else STOP_STRINGS)
    req_id = str(uuid.uuid4())

    t0 = time.perf_counter()
    t_first = None
    t_last  = None
    text = ""
    num_generated = 0
    prompt_dict = {"prompt_token_ids": prompt_ids}
    _apc_on = bool(int(os.environ.get("SKIPPAD_INJECTION_AWARE_APC", "0")))
    if _apc_on and cache_salt_override:
        prompt_dict["cache_salt"] = cache_salt_override
    async for out in engine.generate(
            prompt_dict, params, request_id=req_id):
        now = time.perf_counter()
        if t_first is None:
            t_first = now
        t_last = now
        text = out.outputs[0].text
        num_generated = (len(out.outputs[0].token_ids)
                         if out.outputs[0].token_ids else 0)

    ttft_ms      = (t_first - t0)      * 1000 if t_first else None
    user_ttft_ms = (t_first - t_user)  * 1000 if t_first else None
    decode_ms    = (t_last  - t_first) * 1000 if (t_first and t_last) else None
    total_ms     = (t_last  - t0)      * 1000 if t_last else None

    return text, {
        "ttft_ms":       ttft_ms,
        "user_ttft_ms":  user_ttft_ms,
        "decode_ms":     decode_ms,
        "total_gen_ms":  total_ms,
        "num_generated": num_generated,
        "prompt_tokens": len(prompt_ids),
    }


# ── Utility ───────────────────────────────────────────────────────────────────

def mean(lst):
    lst = [x for x in lst if x is not None]
    return np.mean(lst) if lst else float("nan")


def tokens_per_sec(lat):
    """Compute decode tokens/sec from a latency dict."""
    if lat and lat.get("decode_ms") and lat.get("num_generated", 0) > 1:
        return lat["num_generated"] / (lat["decode_ms"] / 1000)
    return None
