"""TeleRAG + Slipstream: Slipstream as a plug-in for the CPU part of TeleRAG's search.

TeleRAG's pipeline is unchanged up to retrieval: HyDE with the lookahead
prefetch alongside it, then GPU search of the prefetched data in parallel with
faiss on the CPU for the probed clusters that missed the GPU. TeleRAG waits for
both and merges them into the top-K before answering. Here the answer starts as
soon as the GPU search is done, and the CPU part continues during decoding:

  1. When the GPU search finishes, merge it with whatever the CPU has finished
     so far. With c of the nprobe clusters covered (GPU hits plus CPU-finished
     misses), start with K0 = max(1, floor(c / nprobe * K)) documents, or with
     all K if no CPU work is left.
  2. When the CPU search finishes, merge again. The K - K0 best documents of
     the final ranking that are not in the context yet are injected mid-decode
     with Slipstream (run_masked_pad_streaming_inject).

The context keeps TeleRAG's K documents. It equals TeleRAG's top-K unless a
starting document drops out of the final top-K (injected KV cannot be taken
back); `same_as_telerag` records that. The CPU search covers the missed
clusters one at a time in nprobe order (RAGAccIndex.search_split_start), so its
progress is known when the GPU search ends.

Controls (--inject-mode):
  none  same start, but the CPU results are dropped: no injection (the CPU
        search still runs to the end in the background)
  wait  wait for the CPU search, start with the final top-K, no injection:
        TeleRAG's timing on the same engine and prompt layout as the plug-in

Runs in Slipstream's environment (its vLLM, the Experiment 1 `ours` settings);
TeleRAG's retrieval service runs in its own process as in eval_telerag_e2e.py.
Cache off, as in the paper's single-GPU runs.
"""
import asyncio
import json
import math
import os
import sys
import time

import eval_telerag_e2e as base
from ragacc.const import WARM_UP_ITER
from ragacc.pipeline import check_cluster_prefetch
from ragacc.prompt_templates import WARM_UP_QUERY
from ragacc.ragacc import RAGAcc
from ragacc.services import (
    RETRIEVAL_PREFETCH_REQUEST, RETRIEVAL_CLEAR_PREFETCH_DATA_REQUEST,
    RETRIEVAL_SEARCH_SPLIT_START_REQUEST, RETRIEVAL_SEARCH_SPLIT_FINISH_REQUEST,
)


def ranked(*parts):
    """Merge (distances, ids) lists by score, as RAGAccIndex.merge_search_results does."""
    return sorted(((d, i) for D, I in parts for d, i in zip(D, I) if i >= 0),
                  key=lambda x: -x[0])


async def run_question(task, ragacc, engine, tokenizer, args, answer_prompt,
                       row_to_docid, text_map):
    from vllm import SamplingParams
    from eval_common import run_masked_pad_streaming_inject
    question, K = task["question"], args.topk
    to_docs = lambda pairs: [{"doc_id": row_to_docid[i], "text": text_map[row_to_docid[i]],
                              "score": d} for d, i in pairs]

    # Untimed, as in TeleRAG's evaluation loop: clear the GPU buffer (cache off).
    await base.retrieval_request(ragacc, RETRIEVAL_CLEAR_PREFETCH_DATA_REQUEST, {})
    t_user = time.perf_counter()

    # 1. HyDE with the lookahead prefetch alongside it (as eval_telerag_e2e.py).
    t = time.perf_counter()
    prefetch_emb = ragacc.txt_to_emb([question])
    embed_q_ms = (time.perf_counter() - t) * 1000.0
    hyde_ids = tokenizer.apply_chat_template(
        [{"role": "system", "content": base.HYDE_SYSTEM},
         {"role": "user", "content": base.HYDE_USER.format(question=question)}],
        add_generation_prompt=True)
    t_pre = time.perf_counter()
    (hyde_text, hyde_lat), (_, prefetch_ms) = await asyncio.gather(
        base.generate(engine, hyde_ids, SamplingParams(temperature=0.0,
                                                       max_tokens=base.HYDE_MAX_TOKENS)),
        base.timed(base.retrieval_request(ragacc, RETRIEVAL_PREFETCH_REQUEST, {
            'prefetch_emb': prefetch_emb, 'prefetch_budget': args.prefetch_budget,
        })),
    )
    pre_llm_ms = (time.perf_counter() - t_pre) * 1000.0

    # 2. Hybrid search, answering as soon as the GPU part is done.
    t = time.perf_counter()
    emb = ragacc.txt_to_emb([hyde_text])
    embed_h_ms = (time.perf_counter() - t) * 1000.0
    reply, split_ms = await base.timed(base.retrieval_request(
        ragacc, RETRIEVAL_SEARCH_SPLIT_START_REQUEST,
        {'emb': emb, 'topk': K, 'nprobe': args.nprobe}))
    s = reply.data
    start = ranked(s["gpu"], s["cpu_partial"])
    pending = s["cpu_done"] < s["n_miss"]
    covered = s["nprobe"] - s["n_miss"] + s["cpu_done"]
    k0 = max(1, math.floor(covered / s["nprobe"] * K)) if pending else K
    info = {}

    async def finish_cpu():
        fin = (await base.retrieval_request(ragacc, RETRIEVAL_SEARCH_SPLIT_FINISH_REQUEST, {})).data
        info["cpu_ms"] = fin["cpu_ms"]
        info["cpu_done_rel_user_ms"] = (time.perf_counter() - t_user) * 1000.0
        final = ranked(s["gpu"], fin["cpu"])
        info["final_ids"] = [i for _, i in final[:K]]
        return final

    if pending and args.inject_mode == "wait":     # TeleRAG's timing: start with the final top-K
        start, k0, pending = await finish_cpu(), K, False
    docs_d = to_docs(start[:k0])

    async def chunks():
        if not pending:
            return
        final = await finish_cpu()
        if args.inject_mode != "inject":
            return
        have = {i for _, i in start[:k0]}
        new = [p for p in final if p[1] not in have][:K - k0]
        if new:
            yield to_docs(new)

    diag = {}
    text, dp_ids, lat = await run_masked_pad_streaming_inject(
        engine, tokenizer, docs_d, question, chunks(), t_user,
        max_d_prime=int(os.environ.get("SKIPPAD_MAX_D_PRIME", 64)),
        max_tokens=answer_prompt.max_tokens, stop=answer_prompt.stop,
        do_qr=True, split_fn=answer_prompt.split_fn, streaming_diag=diag)

    if pending and "final_ids" not in info:      # make sure the CPU thread is done (untimed)
        await finish_cpu()
    final_ids = info.get("final_ids") or [i for _, i in start[:K]]
    doc_ids = [d["doc_id"] for d in docs_d] + list(dp_ids)   # what the answer saw
    return {
        "hyde_text": hyde_text, "hyde_tokens": hyde_lat["n_tokens"],
        "doc_ids": doc_ids, "answer": text,
        "embed_q_ms": embed_q_ms, "prefetch_ms": prefetch_ms, "pre_llm_ms": pre_llm_ms,
        "embed_h_ms": embed_h_ms, "search_ms": split_ms, "retrieval_ms": embed_h_ms + split_ms,
        "gpu_search_ms": s["gpu_ms"], "cpu_search_ms": info.get("cpu_ms"),
        "cpu_done_rel_user_ms": info.get("cpu_done_rel_user_ms"),
        "nprobe": s["nprobe"], "n_miss": s["n_miss"], "cpu_done_at_start": s["cpu_done"],
        "cluster_hit_rate": (s["nprobe"] - s["n_miss"]) / s["nprobe"],
        "inject_mode": args.inject_mode, "k_start": k0, "n_injected": len(dp_ids),
        "same_as_telerag": set(doc_ids) == {row_to_docid[i] for i in final_ids},
        "first_inject_ms": lat.get("first_inject_ms"), "inject_offset_ms": lat.get("inject_offset_ms"),
        "tokens_before_inject": lat.get("tokens_before_inject"),
        "inject_chunk_log": diag.get("chunk_log"),
        "ttft_ms": lat["ttft_ms"], "decode_ms": lat["decode_ms"],
        "user_ttft_ms": lat["user_ttft_ms"],
        "e2e_ms": lat["user_ttft_ms"] + (lat["decode_ms"] or 0) if lat["user_ttft_ms"] else None,
        "num_generated": lat["num_generated"], "prompt_tokens": lat["prompt_tokens"],
    }


def main():
    args = base.parse_args()
    assert args.cpu_search == "faiss" and args.index_type == "ragacc"
    tasks = base.load_tasks(args.tasks, args.num_questions)
    print(f"{len(tasks)} {args.bench} tasks from {args.tasks}", flush=True)
    row_to_docid, text_map = base.load_docs(args.doc_ids, args.texts)
    print(f"{len(row_to_docid)} rows, {len(text_map)} texts", flush=True)

    ragacc = RAGAcc(args)
    assert check_cluster_prefetch(args)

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
    answer_prompt = base.AnswerPrompt(args.answer_prompt, args.bench, tokenizer)

    run = lambda task: loop.run_until_complete(run_question(
        task, ragacc, engine, tokenizer, args, answer_prompt, row_to_docid, text_map))
    for _ in range(WARM_UP_ITER):
        run({"question": WARM_UP_QUERY})

    done = set()
    if os.path.exists(args.output):
        with open(args.output) as f:
            done = {json.loads(line)["idx"] for line in f}
        print(f"resume: {len(done)} done", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    config = {
        "system": "telerag+slipstream", "inject_mode": args.inject_mode,
        "pipeline": "linear(hyde)", "bench": args.bench,
        "index_type": args.index_type, "cpu_search": args.cpu_search,
        "nprobe": args.nprobe, "topk": args.topk,
        "prefetch_budget_gb": args.prefetch_budget, "vm_size_gb": args.vm_size,
        "cross_query_cache": 0, "answer_prompt": args.answer_prompt, "llm": args.llm_model,
        "dtype": args.llm_dtype, "max_model_len": args.llm_max_model_len, "apc": args.llm_enable_apc,
        "skippad_env": {k: v for k, v in os.environ.items() if k.startswith("SKIPPAD_")},
        "llm_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "retrieval_gpu": args.retrieval_gpu_id,
    }
    with open(args.output, "a") as fout:
        for k, task in enumerate(tasks):
            if task["idx"] in done:
                continue
            r = run(task)
            fout.write(json.dumps({**task, **r, "config": config}) + "\n")
            fout.flush()
            if k % 20 == 0:
                print(f"[{k}/{len(tasks)}] user_ttft {r['user_ttft_ms']:.0f}ms (search {r['search_ms']:.0f}, "
                      f"k_start {r['k_start']}/{args.topk}, injected {r['n_injected']}, "
                      f"cpu done +{r['cpu_done_rel_user_ms'] or 0:.0f}ms) hit {r['cluster_hit_rate']:.2f}",
                      flush=True)

    engine.shutdown()
    loop.close()
    del ragacc


if __name__ == "__main__":
    main()
