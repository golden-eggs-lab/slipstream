#!/usr/bin/env python3
"""Deterministic replay harness (step 2; step 1 is order_ablation_scores.py).

Paper experiments that use it (arms below):
  Experiment 4  (effect of precision)      --arm orig vs. --arm clean --gold oneshot
  Experiment 5  (cardinality, controls)    --arm cap (matched cardinality), --arm static_same
                                           (matched evidence), against --arm orig
  Experiment 12 (delivery order, H1)       --arm orig / sorted / random (seeds 0, 1, 2)
  Experiment 13 (injection timing, H2)     --arm orig --delay-tokens 8 / 16 / 32 / 64 / 128 / 256

Out-of-order ablation: does the ORDER Slipstream injects D' in cost quality?

Slipstream injects documents in DISCOVERY order -- the order the streaming scan
happens to surface them -- which is not the score order a one-shot retrieval at
b_high would return (A,C,B instead of A,B,C: B lives in a cluster the scan had
not reached when C was already in the window). This script replays each logged
run with the doc SET, the chunk SIZES and the injection TOKEN POSITIONS all held
fixed, varying only the order:

  --arm orig     discovery order, exactly as logged  ("native"; control)
  --arm sorted   descending one-shot b_high score    ("oracle" in-order counterfactual)
  --arm random   uniformly shuffled, per-query seed derived from --seed, bench and idx
  --arm reverse  ascending score                     (worst-first; brackets the effect)
(plus the budget / mechanism arms cap, cap_best, static_same -- see build_plan / amain)
  --arm clean    every injected batch keeps only its gold documents (noise removed);
                 gold = the paper's recall definition per benchmark (see gold_docs), or with
                 --gold oneshot the one-shot b_high top-(K+K') set (see oneshot_docs)
  --delay-tokens N  shift EVERY injection gate N generated tokens later (timing ablation;
                    use with --arm orig). Gates may then fall after decode ends, in which
                    case the chunk lands too late to matter (counted in landed_after_decode).

Why replay the control instead of reusing the logged numbers: in the live system
injection is WALL-CLOCK driven (retrieve producer races the decoder), so its
landing token varies with GPU jitter. Replay gates each chunk on a fixed
generated-token count, so all arms are deterministic and differ only in order.

Benchmarks (Experiment 1 configs): nq_open, hotpot_stream, triviaqa, asqa, mtrag.
Prompt, max_tokens, stop strings, max_d_prime, max_model_len and the quality metric
are taken from each benchmark's own eval script / benchmarks.yaml. ASQA's qa_pairs
and MTRAG's conversation history are not in the logs; they are rebuilt from the
dataset exactly as the original scripts select and order examples, and every
rebuilt question is checked against the logged one.

Inputs: results/exp1_main_e2e/<bench>__ours__qwen-32b__warm.jsonl (the logged run; with
        --index hnsw|annoy|lsh, results/exp_xindex/<bench>_<index>__ours__qwen-32b__warm.jsonl)
        results/order_ablation/scores__<bench>.jsonl (from order_ablation_scores.py)
Output: results/order_ablation/<bench>__<arm>__qwen-32b.jsonl  (<bench>_<index>__... for non-IVF)
        (random: <bench>__random_s<seed>__qwen-32b.jsonl; delay: <bench>__delay<N>__qwen-32b.jsonl)

Usage:
  python experiments/studies/replay/eval_order_ablation.py --bench nq_open --arm sorted --gpu 1
  python experiments/studies/replay/eval_order_ablation.py --bench mtrag --arm random --seed 0
"""
import argparse, asyncio, json, os, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

MODEL_PATH = "/path/to/hf_cache/hub/models--Qwen--Qwen2.5-32B-Instruct"
SRC_DIR = "results/exp1_main_e2e"
XINDEX_DIR = "results/exp_xindex"
OUT_DIR = "results/order_ablation"
WIKI_TEXTS = "data/faiss_wiki/texts.jsonl"

BENCH = {
    # prompt: cot (NQ/TriviaQA CoT split_fn) | plain (default RAG prompt) | history (multi-turn)
    # top_k_dp = K', the per-query D' budget full-context is allowed. Used by the cap* arms.
    "nq_open":       dict(prompt="cot", metric="short_qa", primary="em", top_k_dp=2, max_tokens=200,
                          stop=["!!!!", "????"], max_d_prime=64, max_model_len=4096, texts=WIKI_TEXTS),
    "hotpot_stream": dict(prompt="plain", metric="hotpot", primary="em", top_k_dp=2, max_tokens=200,
                          stop=["!!!!", "????"], max_d_prime=64, max_model_len=4096, texts=WIKI_TEXTS),
    "triviaqa":      dict(prompt="cot", metric="short_qa", primary="em", top_k_dp=2, max_tokens=200,
                          stop=["!!!!", "????"], max_d_prime=64, max_model_len=4096, texts=WIKI_TEXTS),
    "asqa":          dict(prompt="plain", metric="asqa", primary="disambig", top_k_dp=2, max_tokens=300,
                          stop=["!!!!"], max_d_prime=64, max_model_len=4096, texts=WIKI_TEXTS),
    "mtrag":         dict(prompt="history", metric="mtrag", primary="tok_f1", top_k_dp=4, max_tokens=200,
                          stop=["!!!!"], max_d_prime=224, max_model_len=8192,
                          texts="data/faiss_mtrag/texts.jsonl"),
}


def src_path(bench, index="ivf"):
    """The logged Slipstream run: Experiment 1 for IVF, the cross-index sweep (Experiment 2, same
    generation config, only the ANN structure differs) for HNSW / Annoy / LSH."""
    if index == "ivf":
        return f"{SRC_DIR}/{bench}__ours__qwen-32b__warm.jsonl"
    return f"{XINDEX_DIR}/{bench}_{index}__ours__qwen-32b__warm.jsonl"


def load_rows(bench, index="ivf"):
    rows = [json.loads(l) for l in open(src_path(bench, index)) if l.strip()]
    return [r for r in rows if not r.get("is_warmup") and not r.get("error")
            and (r.get("sp_chunk_log") or [])]


def load_scores(bench, index="ivf"):
    """b_high rescan scores (order_ablation_scores.py); only the order arms need them."""
    p = f"{OUT_DIR}/scores__{bench if index == 'ivf' else f'{bench}_{index}'}.jsonl"
    if not os.path.exists(p):
        return {}
    return {json.loads(l)["idx"]: json.loads(l)["scores"]
            for l in open(p) if l.strip()}


def asqa_extras():
    """idx -> (question, qa_pairs, annotations, gold_titles); same selection as eval_asqa.py main()."""
    import datasets
    ds = datasets.load_dataset("din0s/asqa", split="dev")
    return {i: (ex["ambiguous_question"], ex["qa_pairs"], ex["annotations"],
                [wp["title"] for wp in ex["wikipages"]])
            for i, ex in enumerate(list(ds)[:500])}


def mtrag_extras():
    """idx -> (question, history, gold_doc_ids); same selection, ordering and multi-turn build
    as eval_mtrag_stream.py main() with --multi-turn (ANSWERABLE tasks sorted by
    (conversation_id, turn), first 500; history = messages before the last user turn;
    gold = the task's reference contexts)."""
    from eval_mtrag_stream import MTRAG_GEN_TASKS
    all_tasks = [json.loads(l) for l in open(MTRAG_GEN_TASKS) if l.strip()]
    ex = [t for t in all_tasks
          if 'ANSWERABLE' in t.get('Answerability', [''])[0]
          and 'UN' not in t.get('Answerability', [''])[0]]
    ex = sorted(ex, key=lambda t: (t.get("conversation_id", ""), t.get("turn", 0)))[:500]
    role = {"user": "user", "agent": "assistant"}
    out = {}
    for i, t in enumerate(ex):
        msgs = t.get("input", [])
        last = None
        for j, m in enumerate(msgs):
            if m["speaker"] == "user":
                last = j
        if last is None:
            continue
        out[i] = (msgs[last]["text"],
                  [{"role": role[m["speaker"]], "content": m["text"]}
                   for m in msgs[:last] if m["speaker"] in role],
                  [c["document_id"] for c in t.get("contexts", []) if c.get("reference") is True])
    return out


def oneshot_docs(bench, index="ivf"):
    """idx -> the one-shot b_high top-(K+K') set: the records full-context (static_seq) retrieved
    for the same query on the same index, read from its logged run."""
    p = src_path(bench, index).replace("__ours__", "__static_seq__")
    return {r["idx"]: set(r.get("d_doc_ids") or []) for r in (json.loads(l) for l in open(p) if l.strip())
            if not r.get("is_warmup") and not r.get("error")}


def gold_docs(bench, rows, extras, text_map):
    """idx -> the doc_ids (among D and everything injected) that count as gold, using the
    paper's recall definitions: NQ-open / TriviaQA answer recall (the passage contains a gold
    answer as a normalized token substring); HotpotQA supporting-fact titles; ASQA annotated
    wikipages; MTRAG reference contexts (titles compared case-insensitively, as the recall
    code does)."""
    def used(r):
        return list(r.get("d_doc_ids") or []) + [d for c in r["sp_chunk_log"] for d in (c.get("doc_ids") or [])]
    out = {}
    if bench in ("nq_open", "triviaqa"):
        from eval_common import normalize_answer
        toks = {}
        for r in rows:
            golds = [g for g in (normalize_answer(x).split() for x in (r.get("gold_answers") or [])
                                 if x and x.strip()) if g]
            keep = set()
            for d in used(r):
                if d not in toks:
                    toks[d] = normalize_answer(text_map.get(d, "")).split()
                t = toks[d]
                if any(t[i:i + len(g)] == g for g in golds for i in range(len(t) - len(g) + 1)):
                    keep.add(d)
            out[r["idx"]] = keep
        return out
    if bench == "hotpot_stream":
        import datasets
        ds = datasets.load_dataset("hotpot_qa", "fullwiki", split="validation")
        by_q = {ex["question"]: {t.lower() for t in ex["supporting_facts"]["title"]} for ex in ds}
        titles = {r["idx"]: by_q[r["question"]] for r in rows}
    elif bench == "asqa":
        titles = {r["idx"]: {t.lower() for t in extras[r["idx"]][3]} for r in rows}
    else:                                       # mtrag: exact document ids
        return {r["idx"]: {d for d in used(r) if d in set(extras[r["idx"]][2])} for r in rows}
    return {r["idx"]: {d for d in used(r) if d.lower() in titles[r["idx"]]} for r in rows}


def build_plan(r, scores, arm, kp=None, seed=0, bench="", gold=None):
    """Same chunk sizes and injection token gates; the arm decides doc order/budget.

    order arms (full doc set kept):
      orig / sorted / reverse -- discovery / best-first / worst-first
      random                  -- shuffled with random.Random(f"{seed}-{bench}-{idx}"):
                                 reproducible and independent of run order
    budget arms (D' capped at K' so the model never sees more than full-context's
    K+K' documents):
      cap      -- the first K' documents discovery surfaces, then stop
      cap_best -- the K' highest-scoring documents among those discovered
    noise arm:
      clean    -- every injected batch keeps only its gold documents (`gold`, see gold_docs);
                  a batch with none left is not injected. Each kept document still lands at
                  its batch's original gate, so only the noisy documents are removed.

    Docs the deep-pool rescan could not score (should be none) keep their original
    relative position at the end of the list, and are counted in `n_unscored`.
    """
    chunk_log = r["sp_chunk_log"]
    injected = [d for c in chunk_log for d in (c.get("doc_ids") or [])]
    sizes = [c["n_docs"] for c in chunk_log]

    unscored = [d for d in injected if d not in scores]
    scored = [d for d in injected if d in scores]
    by_score = sorted(scored, key=lambda d: -scores[d]) + unscored
    if arm == "orig":
        order = injected
    elif arm == "sorted":
        order = by_score
    elif arm == "reverse":
        order = list(reversed(by_score))
    elif arm == "random":
        order = list(injected)
        random.Random(f"{seed}-{bench}-{r['idx']}").shuffle(order)
    elif arm == "cap":
        order = injected[:kp]
    elif arm == "static_same":
        order = injected                      # full set, prefilled (see amain)
    elif arm == "cap_best":
        # keep the chosen documents in the order the scan surfaced them, so this
        # differs from `cap` only in WHICH K' are kept, not in their ordering
        keep = set(by_score[:kp])
        order = [d for d in injected if d in keep]
    elif arm != "clean":
        raise ValueError(arm)

    if arm == "clean":
        # filter in place: chunks stay aligned with their gates, and may be empty
        chunks = [[d for d in (c.get("doc_ids") or []) if d in gold] for c in chunk_log]
    else:
        # Re-chunk into the original chunk sizes, truncating once `order` runs out:
        # a capped arm injects fewer, earlier chunks and then simply stops.
        chunks, i = [], 0
        for n in sizes:
            if i >= len(order):
                break
            chunks.append(order[i:i + n])
            i += n

    # Injection token gate: where in the decode the chunk landed in the live run.
    # rel_t0_ms is measured from request start, so subtract TTFT and scale by the
    # observed token rate. Clamped into [1, num_generated] so a gate is always
    # reachable when the replay generates at least as much as the original.
    ttft, dec, n_gen = r["sp_ttft_ms"], r["sp_decode_ms"], r["sp_num_generated"]
    gates = []
    for c in chunk_log:
        if dec and dec > 0 and n_gen:
            g = round((c["rel_t0_ms"] - ttft) / dec * n_gen)
        else:
            g = 1
        gates.append(max(1, min(int(g), max(1, n_gen))))
    gates = sorted(gates)                       # injections are strictly sequential
    return chunks, gates, len(unscored), injected


async def amain(args):
    import eval_common
    from eval_common import run_masked_pad_streaming_inject, run_static_rag

    cfg = BENCH[args.bench]
    rows = load_rows(args.bench, args.index)
    scores_all = load_scores(args.bench, args.index)
    if args.max_examples:
        rows = rows[:args.max_examples]
    print(f"{args.bench} ({args.index}) arm={args.arm}: {len(rows)} examples", flush=True)

    extras = (asqa_extras() if args.bench == "asqa"
              else mtrag_extras() if args.bench == "mtrag" else {})
    for r in rows:                              # rebuilt inputs must match the logged run
        if extras and extras[r["idx"]][0] != r["question"]:
            raise SystemExit(f"{args.bench} idx {r['idx']}: rebuilt question != logged question")

    # Only the documents these runs actually used are needed -- skip the 1.7GB map.
    need = set()
    for r in rows:
        need.update(r.get("d_doc_ids") or [])
        for c in r["sp_chunk_log"]:
            need.update(c.get("doc_ids") or [])
    text_map = {}
    with open(args.texts or cfg["texts"]) as f:
        for line in f:
            rec = json.loads(line)
            if rec["doc_id"] in need:
                text_map[rec["doc_id"]] = rec["text"]
                if len(text_map) == len(need):
                    break
    print(f"  loaded {len(text_map)}/{len(need)} doc texts", flush=True)
    gold_all = {}
    if args.arm == "clean":
        gold_all = (oneshot_docs(args.bench, args.index) if args.gold == "oneshot"
                    else gold_docs(args.bench, rows, extras, text_map))

    os.environ["VLLM_USE_V1"] = "1"
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    print(f"Starting vLLM: {MODEL_PATH.rstrip('/').split('/')[-1]}", flush=True)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=MODEL_PATH, tensor_parallel_size=1, dtype="float16",
        gpu_memory_utilization=0.85, max_model_len=cfg["max_model_len"],
        enable_prefix_caching=bool(int(
            os.environ.get("SKIPPAD_INJECTION_AWARE_APC", "0"))),
    ))
    tokenizer = await engine.get_tokenizer()

    if cfg["prompt"] == "cot":
        from eval_short_qa_common import make_cot_split_fn
        base_split_fn = make_cot_split_fn()
    else:
        base_split_fn = None
    if cfg["metric"] == "short_qa":
        from eval_short_qa_common import extract_cot_answer, em_against_any, f1_against_best
    elif cfg["metric"] == "hotpot":
        from eval_hotpot_stream import exact_match, token_f1
    elif cfg["metric"] == "asqa":
        from eval_asqa import disambig, best_rouge_l, dr_score
    elif cfg["metric"] == "mtrag":
        from eval_mtrag_stream import exact_match, token_f1
        from eval_common import _split_rag_prompt_with_history

    os.makedirs(OUT_DIR, exist_ok=True)
    tag = f"random_s{args.seed}" if args.arm == "random" else args.arm
    if args.arm == "clean" and args.gold == "oneshot":
        tag = "clean_oneshot"
    if args.delay_tokens:
        tag = f"delay{args.delay_tokens}" if args.arm == "orig" else f"{tag}_delay{args.delay_tokens}"
    stem = args.bench if args.index == "ivf" else f"{args.bench}_{args.index}"
    out_p = args.output or f"{OUT_DIR}/{stem}__{tag}__qwen-32b.jsonl"
    from eval_common import ResumableJSONL
    saver = ResumableJSONL(out_p)
    if saver.skip_count:
        print(f"  resume: skipping {saver.skip_count} done", flush=True)

    from tqdm import tqdm
    for i, r in enumerate(tqdm(rows, desc=f"{args.bench}:{tag}")):
        if saver.should_skip(i):
            continue
        chunks, gates, n_unscored, injected = build_plan(
            r, scores_all.get(r["idx"], {}), args.arm, kp=cfg["top_k_dp"],
            seed=args.seed, bench=args.bench, gold=gold_all.get(r["idx"]))
        gates = [g + args.delay_tokens for g in gates]   # timing ablation (0 = native timing)
        docs_d = [{"doc_id": d, "text": text_map[d]}
                  for d in (r.get("d_doc_ids") or []) if d in text_map]
        split_fn = base_split_fn
        if cfg["prompt"] == "history":
            hist = extras[r["idx"]][1]
            if hist:
                def split_fn(tok, docs, query, _h=hist):
                    return _split_rag_prompt_with_history(tok, docs, query, _h)
        holder = {}
        landed_after_decode = 0
        release_tokens = []

        async def chunk_gen():
            """Yield each canned chunk once decode has produced `gate` tokens."""
            nonlocal landed_after_decode
            for ci, ids in enumerate(chunks):
                if not ids:                      # clean arm: the whole batch was noise
                    continue
                gate = gates[ci]
                while (holder.get("n") or 0) < gate and not holder.get("done"):
                    await asyncio.sleep(0.001)
                if holder.get("done") and (holder.get("n") or 0) < gate:
                    landed_after_decode += 1     # decode ended first; no causal effect
                release_tokens.append(holder.get("n") or 0)
                docs = [{"doc_id": d, "text": text_map[d]} for d in ids if d in text_map]
                if docs:
                    yield docs

        t_user = time.perf_counter()
        try:
            if args.arm == "static_same":
                # Same documents Slipstream ends up with (D + everything it injected,
                # in the order they sit in its KV), but PREFILLED upfront instead of
                # injected mid-decode. Identical context on both sides, so any gap is
                # the injection mechanism itself -- not the document set.
                all_docs = docs_d + [{"doc_id": d, "text": text_map[d]}
                                     for c in chunks for d in c if d in text_map]
                text, lat = await run_static_rag(
                    engine, tokenizer, all_docs, r["question"], t_user,
                    max_tokens=cfg["max_tokens"], stop=cfg["stop"], split_fn=split_fn)
                dp_ids = [d for c in chunks for d in c]
            else:
                text, dp_ids, lat = await run_masked_pad_streaming_inject(
                    engine, tokenizer, docs_d, r["question"], chunk_gen(), t_user,
                    max_d_prime=cfg["max_d_prime"], max_tokens=cfg["max_tokens"],
                    stop=cfg["stop"], do_qr=True, split_fn=split_fn, gen_text_holder=holder)
        except Exception as e:
            import traceback; traceback.print_exc()
            saver.save({"idx": r["idx"], "error": str(e)})
            continue

        out = {"idx": r["idx"], "question": r["question"], "arm": args.arm,
               "d_doc_ids": r.get("d_doc_ids"), "dp_doc_ids": dp_ids,
               "injected_order": [d for c in chunks for d in c],
               "orig_order": injected, "gates": gates,
               "release_tokens": release_tokens,
               "n_unscored": n_unscored, "landed_after_decode": landed_after_decode,
               "answer": text, "orig_answer": r.get("answer"),
               **({"seed": args.seed} if args.arm == "random" else {}),
               **({"gold": args.gold, "gold_doc_ids": sorted(gold_all[r["idx"]]),
                   "n_dropped": len(injected) - sum(len(c) for c in chunks)}
                  if args.arm == "clean" else {}),
               "delay_tokens": args.delay_tokens,
               **{f"sp_{k}": v for k, v in lat.items() if k != "token_logprobs"}}
        if cfg["metric"] == "short_qa":
            gold = r["gold_answers"]
            ext = extract_cot_answer(text)
            out.update({"gold_answers": gold, "extracted_answer": ext,
                        "em": em_against_any(ext, gold),
                        "tok_f1": f1_against_best(ext, gold)})
        elif cfg["metric"] == "asqa":
            qa_pairs, annotations = extras[r["idx"]][1:3]
            rl, dis = best_rouge_l(text, annotations), disambig(text, qa_pairs)
            out.update({"gold_answer": r.get("gold_answer"),
                        "rouge_l": rl, "disambig": dis, "dr": dr_score(rl, dis)})
        else:                                   # hotpot / mtrag
            gold = r["gold_answer"]
            out.update({"gold_answer": gold,
                        "em": exact_match(text, gold),
                        "tok_f1": token_f1(text, gold)})
        saver.save(out)

        if (i + 1) % 50 == 0:
            vals = [x[cfg["primary"]] for x in saver.current_results()
                    if not x.get("error") and x.get(cfg["primary"]) is not None]
            if vals:
                tqdm.write(f"  [{i+1}] {cfg['primary']}={sum(vals)/len(vals):.4f}")

    res = saver.finalize()
    valid = [x for x in res if not x.get("error")]
    vals = [x[cfg["primary"]] for x in valid if x.get(cfg["primary"]) is not None]
    print(f"\n{args.bench} / {tag}: n={len(valid)}  {cfg['primary']}={sum(vals)/max(len(vals),1):.4f}")
    print(f"  chunks that landed after decode ended: "
          f"{sum(x.get('landed_after_decode', 0) for x in valid)}")
    print(f"saved → {out_p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=sorted(BENCH))
    ap.add_argument("--arm", required=True,
                    choices=["orig", "sorted", "random", "reverse", "cap", "cap_best", "static_same",
                             "clean"])
    ap.add_argument("--seed", type=int, default=0, help="global seed for --arm random")
    ap.add_argument("--delay-tokens", type=int, default=0,
                    help="shift every injection gate this many generated tokens later")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--gold", default="benchmark", choices=["benchmark", "oneshot"],
                    help="--arm clean: what counts as gold -- the benchmark's gold (gold_docs) or the "
                         "one-shot b_high top-(K+K') set full-context retrieves (oneshot_docs)")
    ap.add_argument("--index", default="ivf", choices=["ivf", "hnsw", "annoy", "lsh"],
                    help="which logged run to replay: Experiment 1 (ivf) or the cross-index sweep (Experiment 2)")
    ap.add_argument("--texts", default=None, help="override the bench's texts.jsonl")
    ap.add_argument("--max-examples", type=int, default=0)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)
    asyncio.get_event_loop().run_until_complete(amain(args))


if __name__ == "__main__":
    main()
