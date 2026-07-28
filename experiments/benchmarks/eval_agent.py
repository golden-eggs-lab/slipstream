#!/usr/bin/env python3
"""ReAct agent over HotpotQA-fullwiki — STEP 1: BASELINE (blocking tool calls).

A basic ReAct loop (Thought -> Action: Search[query] -> Observation -> ... -> Answer) whose only
tool is RAG search over the wiki index. This is the "agent shell, RAG inside" workload — a
non-linear, adaptive, multi-step version of the linear gen-as-query task. STANDALONE: reuses the
wiki index / retrieval / HotpotQA loader / metrics from the eval modules but touches no existing
code path.

METHODS (map to the paper's Small/Full/Ours, at the retrieval TOOL):
  small   (baseline, THIS FILE): each Search retrieves K docs, BLOCKS, appends Observation.
  full    (static, TODO step 3): each Search retrieves K+K' docs, blocks, all in-context.
  ours    (TODO step 2): each Search's retrieval is STREAMING-INJECTED into the agent's
          reasoning decode (latency hidden) instead of blocking.

METRIC: user-TTFT = wall-clock from the user query to the FIRST TOKEN of the final Answer — all
planning / tool-calls / error-handling / intermediate reasoning count as the wait. Plus EM/F1.

Usage: python scripts/eval_agent.py [--method small] [--max-examples N] [--gpu G]
"""
import os, sys, time, uuid, argparse, asyncio, re, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import eval_common
from eval_common import EMBED_MODEL, MODEL_PATH, MAX_D_PRIME, run_masked_pad_streaming_inject
from eval_nq import retrieve_faiss, load_text_map, em_against_any, f1_against_best
from eval_piperag_hotpot import _load_hotpot

MAX_STEPS = 6            # hard cap on ReAct iterations (error handling: force-answer after)
STEP_MAX_TOKENS = 320   # per-step generation budget
ANSWER_MAX_TOKENS = 96

REACT_SYS = (
    "You answer multi-hop questions using a Wikipedia Search tool. Reason step by step in this "
    "EXACT format, one action per step:\n"
    "Thought: <your reasoning>\n"
    "Action: Search[<a focused search query>]\n"
    "(the system returns) Observation: <retrieved documents>\n"
    "Repeat Thought/Action/Observation as needed. When you can answer, output:\n"
    "Thought: <final reasoning>\n"
    "Answer: <the short final answer>\n")

FEWSHOT = (
    "Question: Which magazine was started first, Arthur's Magazine or First for Women?\n"
    "Thought: I need the founding year of each magazine.\n"
    "Action: Search[Arthur's Magazine founded year]\n"
    "Observation: Arthur's Magazine was an American literary periodical first published in 1844.\n"
    "Thought: Now the other one.\n"
    "Action: Search[First for Women magazine founded year]\n"
    "Observation: First for Women is a woman's magazine launched in 1989.\n"
    "Thought: 1844 is before 1989.\n"
    "Answer: Arthur's Magazine\n")

ACTION_RE = re.compile(r"Action:\s*Search\[(.*?)\]", re.IGNORECASE | re.DOTALL)
ANSWER_RE = re.compile(r"Answer:\s*(.*)", re.IGNORECASE | re.DOTALL)


async def gen(engine, tokenizer, prompt, stop, max_tokens, t_user, want_answer_ttft):
    """One generation step. Returns (text, first_answer_ttft_ms|None). Streams to catch the
    wall-clock at which 'Answer:' first appears (= user-perceived time-to-answer)."""
    from vllm import SamplingParams, TokensPrompt
    ids = tokenizer.encode(prompt)
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, stop=stop)
    rid = f"react-{uuid.uuid4().hex[:8]}"
    text = ""
    ans_ttft = None
    async for out in engine.generate(TokensPrompt(prompt_token_ids=ids), sp, rid):
        text = out.outputs[0].text
        if want_answer_ttft and ans_ttft is None and "Answer:" in text:
            ans_ttft = (time.perf_counter() - t_user) * 1000.0
    return text, ans_ttft


async def react_small(engine, tokenizer, index, row_to_docid, text_map, encoder,
                      question, top_k, nprobe):
    """BASELINE blocking ReAct: each Search blocks on retrieval before continuing."""
    transcript = f"{FEWSHOT}\nQuestion: {question}\n"
    seen = set()
    t_user = time.perf_counter()
    n_search, retrieve_ms = 0, 0.0
    answer, ans_ttft = None, None
    for step in range(MAX_STEPS):
        prompt = REACT_SYS + "\n" + transcript
        # stop before a (possibly hallucinated) Observation; also stop after an Answer line
        chunk, a_ttft = await gen(engine, tokenizer, prompt, ["\nObservation:", "Observation:"],
                                  STEP_MAX_TOKENS, t_user, want_answer_ttft=True)
        transcript += chunk
        if a_ttft is not None:
            ans_ttft = a_ttft
        m_ans = ANSWER_RE.search(chunk)
        if m_ans:
            answer = m_ans.group(1).strip().split("\n")[0].strip()
            break
        m_act = ACTION_RE.search(chunk)
        if not m_act:
            break                              # no action, no answer → stuck; give up this step
        query = m_act.group(1).strip()
        _t = time.perf_counter()
        docs = retrieve_faiss(index, row_to_docid, text_map, encoder, query, top_k, nprobe,
                              exclude_ids=list(seen))
        retrieve_ms += (time.perf_counter() - _t) * 1000.0
        n_search += 1
        for d in docs:
            seen.add(d["doc_id"])
        obs = " ".join(d["text"][:400] for d in docs) if docs else "No results."
        transcript += f"\nObservation: {obs}\nThought:"
    if answer is None:                          # force-answer fallback
        prompt = REACT_SYS + "\n" + transcript + "\nAnswer:"
        chunk, _ = await gen(engine, tokenizer, prompt, ["\n"], ANSWER_MAX_TOKENS, t_user, False)
        answer = chunk.strip().split("\n")[0].strip()
        if ans_ttft is None:
            ans_ttft = (time.perf_counter() - t_user) * 1000.0
    total_ms = (time.perf_counter() - t_user) * 1000.0   # measured AFTER fallback so uTTFT <= total
    return {"answer": answer, "user_ttft_ms": ans_ttft, "total_ms": total_ms,
            "n_search": n_search, "retrieve_ms": retrieve_ms, "n_steps": step + 1}


SEARCH_RE = re.compile(r"Search\[(.*?)\]", re.IGNORECASE | re.DOTALL)
OURS_INSTR = (
    "Answer this multi-hop question by reasoning step by step. Whenever you need a fact, write on "
    "its own line: Search[<a focused query>] . The retrieved information is AUTOMATICALLY injected "
    "into your context — just continue reasoning (do NOT write 'Observation'). When ready, finish "
    "with: Answer: <the short final answer>.\n\nQuestion: ")


def make_agent_producer(index, row_to_docid, text_map, encoder, docs_d, question, gen_text_holder,
                        top_k_dp, nprobe, max_searches, t_user, diag):
    """docs_chunk_gen for OURS: watch the streaming reasoning for NEW `Search[query]` calls,
    retrieve, and yield docs (→ streaming-injected as D' KV, no blocking, no Observation prefill).
    Records answer_ttft when 'Answer:' first appears.

    NOTE: always yields at least ONE injection (an initial retrieval for the question = the agent's
    implicit first search). The Branch-④ machinery reserves QReprefill/inject slots at submission
    and DEADLOCKS (GPU 0% util) if zero D' prefills ever arrive; guaranteeing >=1 inject avoids it."""
    seen = {d["doc_id"] for d in docs_d}
    diag.update(n_search=0, retrieve_ms=0.0, answer_ttft_ms=None, query_log=[])
    STALL = int(os.environ.get("AGENT_STALL_POLLS", "40"))

    async def _retrieve(q):
        _t = time.perf_counter()
        docs = await asyncio.to_thread(retrieve_faiss, index, row_to_docid, text_map, encoder,
                                       q, top_k_dp, nprobe, list(seen))
        diag["retrieve_ms"] += (time.perf_counter() - _t) * 1000.0
        nd = [d for d in docs if d["doc_id"] not in seen][:top_k_dp]
        if nd:
            seen.update(d["doc_id"] for d in nd)
            diag["n_search"] += 1
            diag["query_log"].append(q[:100])
        return nd

    async def docs_chunk_gen():
        nd0 = await _retrieve(question)             # guaranteed initial inject (implicit 1st search)
        if nd0:
            yield nd0
        processed, last_n, stall = 0, -1, 0
        while True:
            txt = gen_text_holder.get("text", ""); n = gen_text_holder.get("n", 0)
            if diag["answer_ttft_ms"] is None and "Answer:" in txt:
                diag["answer_ttft_ms"] = (time.perf_counter() - t_user) * 1000.0
                break
            stall = stall + 1 if n == last_n else 0
            last_n = n
            if stall >= STALL or diag["n_search"] >= max_searches:
                break
            acts = SEARCH_RE.findall(txt)
            if len(acts) > processed:
                q = acts[processed].strip(); processed += 1
                nd = await _retrieve(q)
                if nd:
                    yield nd
            await asyncio.sleep(0.02)
    return docs_chunk_gen()


async def react_ours(engine, tokenizer, index, row_to_docid, text_map, encoder,
                     question, top_k, top_k_dp, nprobe_low, nprobe_high):
    """OURS (Slipstream): initial D = K docs at the CHEAP nprobe_low (fast first token); every
    subsequent Search[] retrieves D' at the EXPENSIVE nprobe_high and is STREAMING-INJECTED into the
    reasoning decode (overlapped, no blocking, RoPE-lossless) — the high-recall retrieval is hidden."""
    t_user = time.perf_counter()
    docs_d = retrieve_faiss(index, row_to_docid, text_map, encoder, question, top_k, nprobe_low)
    gen_text_holder = {"text": "", "n": 0}
    diag: dict = {}
    producer = make_agent_producer(index, row_to_docid, text_map, encoder, docs_d, question,
                                   gen_text_holder, top_k_dp, nprobe_high, MAX_STEPS, t_user, diag)
    text, dp_ids, lat = await run_masked_pad_streaming_inject(
        engine, tokenizer, docs_d, OURS_INSTR + question, producer, t_user,
        max_d_prime=MAX_D_PRIME, max_tokens=512, stop=None, gen_text_holder=gen_text_holder)
    total_ms = (time.perf_counter() - t_user) * 1000.0
    m = ANSWER_RE.search(text)
    answer = (m.group(1).strip().split("\n")[0].strip() if m
              else (text.strip().split("\n")[-1][:100] if text.strip() else ""))
    ttft = diag.get("answer_ttft_ms") or total_ms
    return {"answer": answer, "user_ttft_ms": ttft, "total_ms": total_ms,
            "n_search": diag.get("n_search", 0), "retrieve_ms": diag.get("retrieve_ms", 0.0),
            "n_steps": diag.get("n_search", 0) + 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="small", choices=["small", "full", "ours"])
    ap.add_argument("--index", default="data/faiss_wiki/index.ivf")
    ap.add_argument("--doc-ids", default="data/faiss_wiki/doc_ids.txt")
    ap.add_argument("--texts", default="data/faiss_wiki/texts.jsonl")
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--top-k-dp", type=int, default=2, help="D' docs (ours inject / full's extra)")
    ap.add_argument("--nprobe-low", type=int, default=1, help="Narrow/baseline recall (cheap, few clusters)")
    ap.add_argument("--nprobe-high", type=int, default=64, help="Broad/static & ours-D' recall (expensive)")
    ap.add_argument("--max-examples", type=int, default=20)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--model", default=None)
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel (2 for 70b/72b)")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--output", default=None)
    ap.add_argument("--type", default="all")
    ap.add_argument("--bench", default="hotpot")
    ap.add_argument("--stratified-sample", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)
    # APC-ON for ALL methods (fair: small/full also cache cross-step re-prefills; ours REQUIRES
    # it — inject/PAD blocks are deregistered post-inject only under APC, else back-to-back inject
    # requests leak block state → 2nd request stalls at GPU 0% util). Must be set before engine spawn.
    os.environ.setdefault("SKIPPAD_INJECTION_AWARE_APC", "1")
    if args.method == "ours":
        # canonical OURS injection env (gen-as-query / util OURSVARS) — the vLLM-side Branch-④ inject is gated
        # on SKIPPAD_INCREMENTAL_INJECT/STREAMING; missing them also stalls the QReprefill pipeline.
        for k, v in {"SKIPPAD_SHADOW_ATTEND_D": "1", "SKIPPAD_KV_ANNEAL_START": "0.9",
                     "SKIPPAD_KV_ANNEAL_STEPS": "20", "SKIPPAD_INCREMENTAL_INJECT": "1",
                     "SKIPPAD_STREAMING_INJECT": "1", "SKIPPAD_STREAMING_INJECT_NO_STABLE": "1",
                     "SKIPPAD_STREAMING_INJECT_GRADUAL_KP": "1"}.items():
            os.environ.setdefault(k, v)

    print(f"Loading index {args.index}")
    index = faiss.read_index(args.index)
    row_to_docid = [l.strip() for l in open(args.doc_ids)]
    text_map = load_text_map(args.texts)
    encoder = SentenceTransformer(EMBED_MODEL)
    model_path = args.model or MODEL_PATH
    os.environ["VLLM_USE_V1"] = "1"
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    _apc = bool(int(os.environ.get("SKIPPAD_INJECTION_AWARE_APC", "0")))
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=model_path, tensor_parallel_size=args.tp, dtype="float16",
        gpu_memory_utilization=0.85, max_model_len=args.max_model_len,
        enable_prefix_caching=_apc))
    tokenizer = asyncio.get_event_loop().run_until_complete(engine.get_tokenizer())

    examples = _load_hotpot(args)[:args.max_examples]
    print(f"{len(examples)} HotpotQA examples, method={args.method}")
    out_path = args.output or f"results/agent_hotpot/{args.method}.jsonl"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    done = sum(1 for _ in open(out_path)) if os.path.exists(out_path) else 0
    if done:
        print(f"  resume: {done} already done, skipping")

    async def run_all():
        rows = [json.loads(l) for l in open(out_path)] if done else []
        for i, ex in enumerate(tqdm(examples, desc=args.method)):
            if i < done:
                continue
            if args.method == "small":             # Narrow: nprobe_low + K docs (cheap, low recall)
                r = await react_small(engine, tokenizer, index, row_to_docid, text_map, encoder,
                                      ex["question"], args.top_k, args.nprobe_low)
            elif args.method == "full":            # Broad/static: nprobe_high + K+K' docs, all blocking
                r = await react_small(engine, tokenizer, index, row_to_docid, text_map, encoder,
                                      ex["question"], args.top_k + args.top_k_dp, args.nprobe_high)
            elif args.method == "ours":            # Slipstream: cheap D (nprobe_low) now, expensive D'
                r = await react_ours(engine, tokenizer, index, row_to_docid, text_map, encoder,
                                     ex["question"], args.top_k, args.top_k_dp,
                                     args.nprobe_low, args.nprobe_high)
            r["em"] = 1.0 if em_against_any(r["answer"], ex["golds"]) else 0.0
            r["f1"] = f1_against_best(r["answer"], ex["golds"])
            r["question"] = ex["question"]; r["gold"] = ex["gold_answer"]
            rows.append(r)
            with open(out_path, "a") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return rows
    rows = asyncio.get_event_loop().run_until_complete(run_all())

    import statistics as st
    print(f"\n=== ReAct-{args.method} (N={len(rows)}) ===")
    print(f"  EM        : {st.mean(r['em'] for r in rows):.3f}")
    print(f"  F1        : {st.mean(r['f1'] for r in rows):.3f}")
    print(f"  user-TTFT : {st.mean(r['user_ttft_ms'] for r in rows if r['user_ttft_ms']):.0f} ms")
    print(f"  total     : {st.mean(r['total_ms'] for r in rows):.0f} ms")
    print(f"  #searches : {st.mean(r['n_search'] for r in rows):.1f}  retrieve {st.mean(r['retrieve_ms'] for r in rows):.0f} ms")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
