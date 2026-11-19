"""TeleRAG end to end on the Experiment 1 benchmarks, with real generation on vanilla vLLM 0.11.0.

This runs TeleRAG's linear (HyDE) pipeline, the one in
ragacc.pipeline.linear_pipeline_evaluation, with real generation in place of
the synthetic replay:

  1. Pre-retrieval LLM. Generate a hypothetical passage for the question
     (HyDE). Meanwhile the retrieval service prefetches the IVF clusters
     closest to the question embedding into its GPU buffer (lookahead
     retrieval).
  2. Retrieval. Embed the passage, search the prefetched clusters on the GPU
     and the missed ones on the CPU, and merge the top-k.
  3. Post-retrieval LLM. Answer from the retrieved documents.

The process layout is TeleRAG's. This process plays the RAG service: it holds
the embedding model and talks to the services over ZMQ. RAGAcc starts the
retrieval service as its own process, bound to the GPU's NUMA node. Generation
runs here through vLLM AsyncLLM, the same engine Slipstream uses. The LLM
service that RAGAcc also starts is idle (--disable-llm), because it only does
synthetic replay. With --index-type faiss the same flow runs without
prefetching and with faiss on the CPU for the whole search, which is TeleRAG's
own baseline.

The per-question steps follow TeleRAG's evaluation loop:

- An untimed step runs before each question. With --cross-query-cache 0, it
  clears the prefetched clusters, as the paper's single-GPU experiments do
  (Sec. 5.2: the cache is only enabled for multi-GPU runs). With 1, it is
  prepare_for_linear_pipeline's cache resize, which keeps the hottest clusters
  of earlier questions on the GPU. The cache fraction is then TeleRAG's default
  of 0.5: the eval scripts try to change it but send a resize request instead.
- Warm-up is 3 iterations on WARM_UP_QUERY, followed by clearing the prefetch
  data.

Tasks come from experiments/studies/telerag/export_telerag_tasks.py: the Experiment 1 questions in
Experiment 1 order. "question" is the retrieval query Slipstream uses (for MTRAG, the
last user turn), and it is also the HyDE input.

With --answer-prompt slipstream (the default), the answer step is Slipstream's
Experiment 1 one for the benchmark: the same prompt builder, generation length and
stop strings. NQ and TriviaQA use the CoT prompt, HotpotQA and ASQA the RAG
prompt, and MTRAG the RAG prompt with the conversation history. The quality gap between the systems then
comes only from the pipelines. Scoring is done afterwards with Slipstream's
scorers (RAG/scripts/compare_telerag.py). With flashrag, the answer prompt is
the one from TeleRAG's NQ trace (FlashRAG): a direct answer, 32 tokens.

Timing follows Slipstream's Experiment 1 convention. user_ttft_ms runs from the
question's arrival, before any retrieval, to the first answer token.
e2e_ms runs to the last answer token.
"""
import argparse
import asyncio
import json
import os
import sys
import time
import uuid

from ragacc.arguments import add_args_for_ragacc
from ragacc.pipeline import check_cluster_prefetch
from ragacc.prompt_templates import WARM_UP_QUERY
from ragacc.ragacc import RAGAcc
from ragacc.services import (
    Request, RETRIEVAL_PREFETCH_REQUEST, RETRIEVAL_SEARCH_REQUEST,
    RETRIEVAL_RESIZE_CACHE_REQUEST, RETRIEVAL_CLEAR_PREFETCH_DATA_REQUEST,
    RETRIEVAL_GET_CACHE_CLUSTERS_OVERLAP_REQUEST,
)
from ragacc.const import WARM_UP_ITER
from ragacc.zmq_utils import async_send_recv

# Slipstream's code (answer prompt, and the injection harness for the plug-in): the release root
SLIPSTREAM_ROOT = os.environ.get("SLIPSTREAM_ROOT", "/path/to/slipstream-release")
SLIPSTREAM_PATHS = [f"{SLIPSTREAM_ROOT}/slipstream", f"{SLIPSTREAM_ROOT}/experiments/benchmarks"]

# HyDE prompt from TeleRAG's NQ trace (FlashRAG's template, whitespace included).
HYDE_SYSTEM = ("Please write a passage to answer the question\n\n"
               "                              Try to include as many key details as possible.\n\n")
HYDE_USER = "Question: {question} \n\n\n                             Passage: "
# Every HyDE passage in the trace is exactly 64 tokens long.
HYDE_MAX_TOKENS = 64

# Answer prompt from TeleRAG's NQ trace (FlashRAG).
FLASHRAG_SYSTEM = ("Answer the question based on the given document."
                   "Only give me the answer and do not output any other words.\n"
                   "The following are given documents.\n\n{reference}")
FLASHRAG_USER = "Question: {question}"
FLASHRAG_MAX_TOKENS = 32

# Answer generation of each Experiment 1 eval script: (max_tokens, stop strings).
SLIPSTREAM_GEN = {
    "nq_open": (200, ["!!!!", "????"]),   # eval_nq.py
    "triviaqa": (200, ["!!!!", "????"]),  # eval_triviaqa.py
    "hotpot_stream": (200, ["!!!!", "????"]),  # eval_hotpot_stream.py
    "asqa": (300, ["!!!!"]),              # eval_asqa.py
    "mtrag": (200, ["!!!!"]),             # eval_mtrag_stream.py
}


def parse_args():
    parser = argparse.ArgumentParser(description="TeleRAG e2e with vLLM.")
    add_args_for_ragacc(parser)
    # RAGAcc forwards every argument to the service processes, whose parsers
    # accept abbreviations, so no name here may be a prefix of a TeleRAG flag.
    parser.add_argument('--bench', choices=sorted(SLIPSTREAM_GEN), required=True)
    parser.add_argument('--tasks', required=True,
                        help="Task file from experiments/studies/telerag/export_telerag_tasks.py.")
    parser.add_argument('--doc-ids', required=True)
    parser.add_argument('--texts', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--num-questions', type=int, default=500)
    parser.add_argument('--answer-prompt', choices=["slipstream", "flashrag"],
                        default="slipstream")
    parser.add_argument('--llm-model', required=True)
    parser.add_argument('--llm-dtype', default="float16")
    parser.add_argument('--llm-gpu-mem-util', type=float, default=0.85)
    parser.add_argument('--llm-max-model-len', type=int, default=4096)
    parser.add_argument('--llm-enable-apc', type=int, default=1)
    parser.add_argument('--cross-query-cache', type=int, default=1, choices=[0, 1])
    parser.add_argument('--inject-mode', choices=["inject", "none", "wait"], default="inject",
                        help="eval_telerag_slipstream.py only")
    args = parser.parse_args()

    # Services: this process is the RAG service; generation runs in-process.
    args.multi_gpu = True
    args.disable_llm = True
    args.gpu_id = 0
    args.tokenizer_model_path = args.llm_model
    if args.prefetch_budget is None:
        raise SystemExit("--prefetch-budget (GB) is required")
    return args


def load_tasks(path, n):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows.sort(key=lambda r: r["idx"])
    return rows[:n]


def load_docs(doc_ids_path, texts_path):
    with open(doc_ids_path) as f:
        row_to_docid = [line.rstrip("\n") for line in f]
    text_map = {}
    with open(texts_path) as f:
        for line in f:
            r = json.loads(line)
            text_map[r["doc_id"]] = r["text"]
    return row_to_docid, text_map


class AnswerPrompt:
    def __init__(self, kind, bench, tokenizer):
        for p in reversed(SLIPSTREAM_PATHS):
            sys.path.insert(0, p)
        import eval_common
        self.kind, self.bench, self.tokenizer = kind, bench, tokenizer
        self.eval_common = eval_common
        if kind == "flashrag":
            self.max_tokens, self.stop = FLASHRAG_MAX_TOKENS, None
            return
        self.max_tokens, self.stop = SLIPSTREAM_GEN[bench]
        if bench in ("nq_open", "triviaqa"):
            from eval_short_qa_common import make_cot_split_fn
            self.split_fn = make_cot_split_fn()
        else:
            self.split_fn = eval_common._split_rag_prompt

    def build(self, docs, task):
        question = task["question"]
        if self.kind == "flashrag":
            reference = "".join(f"Doc {i + 1} (Title: {d['doc_id']}) {d['text']}\n"
                                for i, d in enumerate(docs))
            messages = [{"role": "system", "content": FLASHRAG_SYSTEM.format(reference=reference)},
                        {"role": "user", "content": FLASHRAG_USER.format(question=question)}]
            return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        if self.bench == "mtrag" and task.get("history"):
            # eval_mtrag_stream.py --multi-turn: history before the docs and the question
            ctx_ids, q_ids = self.eval_common._split_rag_prompt_with_history(
                self.tokenizer, docs, question, task["history"])
        else:
            ctx_ids, q_ids = self.split_fn(self.tokenizer, docs, question)
        return ctx_ids + q_ids


async def generate(engine, prompt_ids, params):
    """Stream one request; returns text and timestamps of first/last token."""
    t0 = time.perf_counter()
    t_first = t_last = None
    text, n_tokens = "", 0
    async for out in engine.generate({"prompt_token_ids": prompt_ids}, params,
                                     request_id=str(uuid.uuid4())):
        now = time.perf_counter()
        if t_first is None:
            t_first = now
        t_last = now
        text = out.outputs[0].text
        n_tokens = len(out.outputs[0].token_ids)
    return text, {"t0": t0, "t_first": t_first, "t_last": t_last,
                  "n_tokens": n_tokens, "prompt_tokens": len(prompt_ids)}


async def retrieval_request(ragacc, req_type, req_args):
    return await async_send_recv(ragacc.retrieval_service_addr,
                                 Request(req_type, req_args), byte_mode=False)


async def timed(coro):
    t0 = time.perf_counter()
    r = await coro
    return r, (time.perf_counter() - t0) * 1000.0


async def run_question(task, ragacc, engine, tokenizer, args, use_prefetch,
                       answer_prompt, row_to_docid, text_map):
    from vllm import SamplingParams
    question = task["question"]

    # Preparation (untimed in TeleRAG): clear the GPU buffer, or keep the
    # hottest clusters of earlier questions.
    await retrieval_request(ragacc, RETRIEVAL_RESIZE_CACHE_REQUEST
                            if args.cross_query_cache else RETRIEVAL_CLEAR_PREFETCH_DATA_REQUEST, {})

    t_user = time.perf_counter()

    # 1. Pre-retrieval LLM (HyDE), with the lookahead prefetch alongside it.
    t = time.perf_counter()
    prefetch_emb = ragacc.txt_to_emb([question]) if use_prefetch else None
    embed_q_ms = (time.perf_counter() - t) * 1000.0
    hyde_ids = tokenizer.apply_chat_template(
        [{"role": "system", "content": HYDE_SYSTEM},
         {"role": "user", "content": HYDE_USER.format(question=question)}],
        add_generation_prompt=True)
    hyde_params = SamplingParams(temperature=0.0, max_tokens=HYDE_MAX_TOKENS)
    t_pre = time.perf_counter()
    if use_prefetch:
        (hyde_text, hyde_lat), (_, prefetch_ms) = await asyncio.gather(
            generate(engine, hyde_ids, hyde_params),
            timed(retrieval_request(ragacc, RETRIEVAL_PREFETCH_REQUEST, {
                'prefetch_emb': prefetch_emb,
                'prefetch_budget': args.prefetch_budget,
            })),
        )
    else:
        hyde_text, hyde_lat = await generate(engine, hyde_ids, hyde_params)
        prefetch_ms = 0.0
    pre_llm_ms = (time.perf_counter() - t_pre) * 1000.0

    # 2. Retrieval with the HyDE passage as the query.
    t = time.perf_counter()
    emb = ragacc.txt_to_emb([hyde_text])
    embed_h_ms = (time.perf_counter() - t) * 1000.0
    reply, search_ms = await timed(retrieval_request(ragacc, RETRIEVAL_SEARCH_REQUEST, {
        'emb': emb, 'topk': args.topk, 'nprobe': args.nprobe,
        'gpu_only_search': args.gpu_only_search, 'cpu_only_search': False,
        'runtime_fetch': False, 'fetch_emb': None, 'fetch_nprobe': None,
    }))
    _, ids = reply.data['results']
    doc_ids = [row_to_docid[i] for i in ids[0] if i >= 0]
    docs = [{"doc_id": d, "text": text_map[d]} for d in doc_ids if d in text_map]
    retrieval_ms = embed_h_ms + search_ms

    # 3. Post-retrieval LLM.
    answer_ids = answer_prompt.build(docs, task)
    answer_params = SamplingParams(temperature=0.0, max_tokens=answer_prompt.max_tokens,
                                   stop=answer_prompt.stop)
    text, ans_lat = await generate(engine, answer_ids, answer_params)

    # Untimed: share of the nprobe clusters of the search that were on the GPU.
    hit = None
    if use_prefetch:
        r = await retrieval_request(ragacc, RETRIEVAL_GET_CACHE_CLUSTERS_OVERLAP_REQUEST,
                                    {'emb': emb, 'nprobe': args.nprobe})
        hit = r.data['overlap'] / r.data['total_count']

    ms = lambda a, b: (b - a) * 1000.0 if (a and b) else None
    return {
        "hyde_text": hyde_text, "hyde_tokens": hyde_lat["n_tokens"],
        "doc_ids": doc_ids, "answer": text,
        "embed_q_ms": embed_q_ms, "prefetch_ms": prefetch_ms,
        "hyde_ttft_ms": ms(hyde_lat["t0"], hyde_lat["t_first"]),
        "pre_llm_ms": pre_llm_ms, "embed_h_ms": embed_h_ms, "search_ms": search_ms,
        "retrieval_ms": retrieval_ms, "cluster_hit_rate": hit,
        "ttft_ms": ms(ans_lat["t0"], ans_lat["t_first"]),
        "decode_ms": ms(ans_lat["t_first"], ans_lat["t_last"]),
        "user_ttft_ms": ms(t_user, ans_lat["t_first"]),
        "e2e_ms": ms(t_user, ans_lat["t_last"]),
        "num_generated": ans_lat["n_tokens"], "prompt_tokens": ans_lat["prompt_tokens"],
    }


def main():
    args = parse_args()
    tasks = load_tasks(args.tasks, args.num_questions)
    print(f"{len(tasks)} {args.bench} tasks from {args.tasks}", flush=True)
    row_to_docid, text_map = load_docs(args.doc_ids, args.texts)
    print(f"{len(row_to_docid)} rows, {len(text_map)} texts", flush=True)

    # Starts the retrieval (and idle LLM) services and waits for them, so the
    # vLLM engine below profiles GPU memory after the prefetch buffer exists.
    ragacc = RAGAcc(args)
    use_prefetch = check_cluster_prefetch(args)

    os.environ.setdefault("VLLM_USE_V1", "1")
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=args.llm_model, dtype=args.llm_dtype,
        gpu_memory_utilization=args.llm_gpu_mem_util,
        max_model_len=args.llm_max_model_len,
        enable_prefix_caching=bool(args.llm_enable_apc),
    ))
    tokenizer = loop.run_until_complete(engine.get_tokenizer())
    answer_prompt = AnswerPrompt(args.answer_prompt, args.bench, tokenizer)

    run = lambda task: loop.run_until_complete(run_question(
        task, ragacc, engine, tokenizer, args, use_prefetch, answer_prompt,
        row_to_docid, text_map))

    for _ in range(WARM_UP_ITER):
        run({"question": WARM_UP_QUERY})
    loop.run_until_complete(retrieval_request(ragacc, RETRIEVAL_CLEAR_PREFETCH_DATA_REQUEST, {}))

    done = set()
    if os.path.exists(args.output):
        with open(args.output) as f:
            done = {json.loads(line)["idx"] for line in f}
        print(f"resume: {len(done)} done", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    config = {
        "system": "telerag", "pipeline": "linear(hyde)", "bench": args.bench,
        "index_type": args.index_type, "cpu_search": args.cpu_search,
        "prefetch": use_prefetch, "nprobe": args.nprobe, "topk": args.topk,
        "prefetch_budget_gb": args.prefetch_budget, "vm_size_gb": args.vm_size,
        "cross_query_cache": args.cross_query_cache,
        "answer_prompt": args.answer_prompt, "llm": args.llm_model, "dtype": args.llm_dtype,
        "max_model_len": args.llm_max_model_len, "apc": args.llm_enable_apc,
        # physical GPUs: generation runs in this process; RAGAcc starts the
        # retrieval service with CUDA_VISIBLE_DEVICES=retrieval_gpu_id
        "llm_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "retrieval_gpu": args.retrieval_gpu_id,
    }
    with open(args.output, "a") as fout:
        for k, task in enumerate(tasks):
            if task["idx"] in done:
                continue
            r = run(task)
            rec = {**task, **r, "config": config}
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            if k % 20 == 0:
                print(f"[{k}/{len(tasks)}] user_ttft {rec['user_ttft_ms']:.0f}ms "
                      f"(pre-LLM {rec['pre_llm_ms']:.0f}, retrieval {rec['retrieval_ms']:.0f}, "
                      f"prefill {rec['ttft_ms']:.0f}) hit {rec['cluster_hit_rate']}", flush=True)

    engine.shutdown()
    loop.close()
    # RAGAcc.__del__ shuts the retrieval and LLM services down.
    del ragacc


if __name__ == "__main__":
    main()
