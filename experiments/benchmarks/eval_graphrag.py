#!/usr/bin/env python
"""
GraphRAG (KG2RAG instantiation) — STEP 3: 3-method frontier eval on HotpotQA-distractor.

  baseline = Semantic RAG   : seed chunks only (semantic top-k), fed to LLM.
  static   = KG2RAG (full)   : seed → KG-expand → organize+rerank, all chunks upfront.
  ours     = streaming inject : D=seed prefilled immediately, D'=graph-expanded chunks
             injected into PAD during decode (SkipPAD). [added after static validates]

Faithful to KG2RAG: mxbai-embed-large seed retrieval, bge-reranker-large organization,
Llama-3.1-8B generation with KG2RAG's exact GEN_TEMPLATE, k=10, use_tpt=False (hotpot).
Retrieval = the PORT in scripts/kg2rag_retrieval.py. KG = scripts/kg2rag_build_kg.py output.

Validation gate: `static` F1 should reproduce KG2RAG's paper F1 ≈ 0.663 (HotpotQA-distractor).

Usage:
  python scripts/eval_graphrag.py --method static   --n 100
  python scripts/eval_graphrag.py --method baseline --n 100
"""
import os, sys, json, re, time, uuid, argparse, asyncio, collections
sys.path.insert(0, 'scripts')
import kg2rag_retrieval as KG


# ── HotpotQA official F1 (normalize + f1, from hotpot_evaluate_v1) ───────────
def normalize_answer(s):
    def rm_articles(t): return re.sub(r'\b(a|an|the)\b', ' ', t)
    def ws(t): return ' '.join(t.split())
    def rm_punc(t): return ''.join(ch for ch in t if ch not in set('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'))
    return ws(rm_punc(rm_articles(s.lower())))

def f1_score(pred, gold):
    pt = normalize_answer(pred).split()
    gt = normalize_answer(gold).split()
    common = collections.Counter(pt) & collections.Counter(gt)
    ns = sum(common.values())
    if ns == 0:
        return 0.0, 0.0, 0.0
    p = ns / len(pt); r = ns / len(gt)
    return (2 * p * r) / (p + r), p, r

def em_score(pred, gold):
    return float(normalize_answer(pred) == normalize_answer(gold))


# Idea 3 (GRAPHRAG_LONG_ANSWER=1): CoT prompt → LONG reasoning generation (gives the
# streamed D' injection decode-time to actually influence the answer, unlike the 2-4 token
# factoid answers). Generation is long, but extract_answer() takes only the final
# "The answer is <X>" → the SCORED answer stays short, so F1/EM work unchanged. Fair:
# baseline/static/ours all use this prompt. Env default = original short factoid template.
GEN_TEMPLATE_COT = (
    'Context information is below.\n{context_str}\n'
    'Reason step by step based on the context and your own knowledge, then finish with '
    '"The answer is <answer>" where the answer is as few words as possible.\n'
    'Q: Were Scott Derrickson and Ed Wood of the same nationality?\n'
    'A: Scott Derrickson is an American director and screenwriter. Ed Wood was an American filmmaker. '
    'Both were American, so they share the same nationality. The answer is Yes.\n'
    'Q: Who was born earlier, Emma Bull or Virginia Woolf?\n'
    'A: Emma Bull is an American author born in 1954. Virginia Woolf was an English writer born in 1882. '
    'Since 1882 is earlier than 1954, Woolf was born earlier. The answer is Adeline Virginia Woolf.\n'
    'Q: The arena where the Lewiston Maineiacs played their home games can seat how many people?\n'
    'A: The Lewiston Maineiacs played their home games at the Androscoggin Bank Colisee. '
    'That arena has a seating capacity of 3,677. The answer is 3,677 seated.\n'
    'Q: What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?\n'
    'A: The film Kiss and Tell featured Shirley Temple as Corliss Archer. Shirley Temple Black later served '
    'as the United States Chief of Protocol. The answer is Chief of Protocol.\n'
    '---------------------\nQ: {query_str}\nA: '
)


# ── KG2RAG prompt as a split_fn (PAD goes right after the D context block) ───
def make_kg2rag_split_fn(no_pad_note=''):
    SENT = '<<<KG2RAG_PAD_HERE>>>'
    if os.environ.get('GRAPHRAG_LONG_ANSWER') == '1':
        _tmpl = GEN_TEMPLATE_COT
    elif os.environ.get('GRAPHRAG_MINIMAL_LONG') == '1':
        # truly-minimal: KG2RAG's ORIGINAL prompt, ONLY drop the short-answer constraint
        # (few-shot examples left unchanged/short) — tests if that alone lengthens output.
        _tmpl = KG.GEN_TEMPLATE.replace(
            'give a short factoid answer (as few words as possible)',
            'give a detailed answer explaining your reasoning')
    else:
        _tmpl = KG.GEN_TEMPLATE
    tail = _tmpl.split('{context_str}')[1]   # everything after the context slot
    def split_fn(tokenizer, docs, query):
        context = ''.join(d['text'] for d in docs)     # docs already naive_reorder-formatted
        user = 'Context information is below.\n' + context + SENT + tail.format(query_str=query)
        templated = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': user}], add_generation_prompt=True, tokenize=False)
        pre, post = templated.split(SENT)
        ctx_ids = tokenizer.encode(pre, add_special_tokens=False)
        q_ids = tokenizer.encode(post, add_special_tokens=False)
        return ctx_ids, q_ids
    return split_fn


def extract_answer(text):
    """KG2RAG answers are short; take first line, strip 'A:' etc.
    GRAPHRAG_LONG_ANSWER: CoT output → take text after the LAST 'The answer is'."""
    t = text.strip()
    if os.environ.get('GRAPHRAG_LONG_ANSWER') == '1':
        idx = t.lower().rfind('the answer is')
        if idx != -1:
            t = t[idx + len('the answer is'):].strip()
        else:
            t = t.split('\n')[0].strip()          # fallback: model didn't follow format
        # take the final short answer (first line/sentence), strip trailing punctuation
        t = t.split('\n')[0].strip().rstrip('.').strip()
        return t
    for cue in ('Answer:', 'A:'):
        if t.startswith(cue):
            t = t[len(cue):].strip()
    t = t.split('\n')[0].strip()
    return t


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=['baseline', 'static', 'ours'], default='static')
    ap.add_argument('--data', default='/path/to/KG2RAG/data/hotpotqa/hotpot_dev_distractor_v1.json')
    ap.add_argument('--kgdir', default='data/kg2rag/hotpot_distractor/kgs')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--top-k', type=int, default=10)
    ap.add_argument('--setting', choices=['distractor', 'fullwiki'], default='distractor')
    ap.add_argument('--hops', type=int, default=1)
    ap.add_argument('--corpus-n', type=int, default=None, help='fullwiki: #questions whose paragraphs form the GLOBAL corpus (default: all 7405 = 66,581 titles)')
    ap.add_argument('--model', default='/path/to/hf_cache/hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2')
    ap.add_argument('--embedder', default='mixedbread-ai/mxbai-embed-large-v1')
    ap.add_argument('--reranker', default='BAAI/bge-reranker-large')
    ap.add_argument('--max-model-len', type=int, default=8192)
    ap.add_argument('--tp', type=int, default=1)                 # TP=2 for 70b/72b
    ap.add_argument('--gpu-mem-util', type=float, default=0.55)  # 0.85 for big models
    ap.add_argument('--output', default=None)
    ap.add_argument('--recall-only', action='store_true',
                    help='Retrieval-only: log gold-passage recall vs supporting_facts (no LLM). '
                         'Retrieval is LLM-independent, so run once per method.')
    args = ap.parse_args()
    out_path = args.output or f'results/exp_graphrag/hotpot_{args.setting}_{args.method}_m{args.hops}_n{args.n}.jsonl'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    from sentence_transformers import SentenceTransformer, CrossEncoder
    import eval_common
    emb = SentenceTransformer(args.embedder)
    rr = CrossEncoder(args.reranker)

    engine = tokenizer = split_fn = None
    if not args.recall_only:                 # LLM not needed for retrieval-only recall
        os.environ['VLLM_USE_V1'] = '1'
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
            model=args.model, tensor_parallel_size=args.tp, dtype='float16',
            gpu_memory_utilization=args.gpu_mem_util, max_model_len=args.max_model_len,
            enable_prefix_caching=False))
        tokenizer = await engine.get_tokenizer()
        split_fn = make_kg2rag_split_fn()
    # KG2RAG generates a short answer; stop before the next few-shot turn.
    STOP = ['\nQ:', '\nContext'] if os.environ.get('GRAPHRAG_LONG_ANSWER') == '1' \
           else ['\nQ:', '\n\n', '\nContext']   # CoT: keep '\n\n' out so reasoning isn't cut

    import numpy as np
    full_data = json.load(open(args.data))
    data = full_data[:args.n]
    # ── fullwiki: GLOBAL corpus (union of all titles) + embed once (cached) ──
    g_ci = g_kg = g_ents = g_ids = g_texts = g_emb = None
    if args.setting == 'fullwiki':
        corpus = full_data if args.corpus_n is None else full_data[:args.corpus_n]
        g_ci, g_kg, g_ents = {}, {}, set()
        for s in corpus:
            for title, sents in s['context']:
                if title in g_ci: continue
                g_ci[title] = {str(i): f'{title}: {x}' for i, x in enumerate(sents)}
                p = os.path.join(args.kgdir, f'{title.replace("/", "_")}.json')
                if os.path.exists(p):
                    kg = json.load(open(p)); g_kg[title] = kg
                    for v in kg.values():
                        for h, r, t in v: g_ents.add(h.strip()); g_ents.add(t.strip())
        g_ids, g_texts = [], []
        for title, k2t in g_ci.items():
            for k, txt in k2t.items(): g_ids.append(f'{title}##{k}'); g_texts.append(txt)
        cache = f'data/kg2rag/fullwiki_emb_{len(g_ids)}.npy'
        if os.path.exists(cache):
            g_emb = np.load(cache)
        else:
            print(f'  fullwiki: embedding {len(g_ids)} chunks ({len(g_ci)} titles) ...', flush=True)
            g_emb = emb.encode(g_texts, normalize_embeddings=True, batch_size=256, show_progress_bar=True)
            np.save(cache, g_emb)
        print(f'  fullwiki GLOBAL index ready: {len(g_ids)} chunks, {len(g_ci)} titles', flush=True)

    saver = open(out_path, 'w')
    f1s, ems, recalls = [], [], []
    for qi, sample in enumerate(data):
        t_user = time.perf_counter()
        if args.setting == 'fullwiki':
            doc2kg, chunks_index, ents = g_kg, g_ci, g_ents
            qv = emb.encode([sample['question']], normalize_embeddings=True)
            sims = g_emb @ qv[0]
            order = sims.argsort()[::-1][:args.top_k]
            seed = [{'id': g_ids[i], 'text': g_texts[i], 'score': float(sims[i])} for i in order]
        else:
            doc2kg, chunks_index, ents = KG.load_sample_kg(sample, args.kgdir)
            seed = KG.seed_retrieve(sample['question'], chunks_index, emb, args.top_k)

        if args.recall_only:
            # gold-passage recall (same notion as HotpotQA/ASQA/MTRAG): did the retrieved
            # docs cover the gold supporting titles. LLM-independent. Per-method doc set:
            #   baseline = seed ; static = organized ; ours = seed ∪ organized (prefill all
            #   seed + inject organized−seed).  chunk id = 'title##seq' → KG.pid gives title.
            if args.method == 'baseline':
                rids = [n['id'] for n in seed]
            else:
                expanded = KG.kg_expand(seed, doc2kg, ents, chunks_index, hops=args.hops)
                organized, _, _ = KG.kg_organize(expanded, sample['question'], doc2kg,
                                                 chunks_index, rr, args.top_k, use_tpt=False)
                rids = list(organized) if args.method == 'static' \
                    else list(set(n['id'] for n in seed) | set(organized))
            rtitles = set(KG.pid(nid, 'hotpot')[0] for nid in rids)
            gtitles = set(x[0] for x in sample['supporting_facts'])
            rec = len(rtitles & gtitles) / len(gtitles) if gtitles else None
            if rec is not None:
                recalls.append(rec)
            saver.write(json.dumps({'idx': qi, '_id': sample['_id'], 'method': args.method,
                                    'recall': rec, 'n_retrieved_titles': len(rtitles),
                                    'n_gold': len(gtitles)}) + '\n')
            saver.flush()
            if (qi + 1) % 50 == 0:
                print(f'  [{qi+1}/{len(data)}] recall={sum(recalls)/len(recalls):.4f}', flush=True)
            continue

        if args.method == 'baseline':
            if os.environ.get('KG2RAG_RAW_BASELINE'):
                # Faithful "Semantic RAG": raw top-k concatenation in similarity order,
                # NO naive_reorder (entity-grouping / prefix-strip). Tests whether the
                # KG2RAG formatting inflates the seed-only baseline.
                docs = [{'text': n['text'] + '\n'} for n in seed]
            else:
                ctx = KG.naive_reorder([n['id'] for n in seed], chunks_index)
                docs = [{'text': t} for _, t in ctx]
            text, meta = await eval_common.run_baseline(engine, tokenizer, docs, sample['question'],
                                                        t_user, stop=STOP, split_fn=split_fn)
        elif args.method == 'static':
            expanded = KG.kg_expand(seed, doc2kg, ents, chunks_index, hops=args.hops)
            organized, _, _ = KG.kg_organize(expanded, sample['question'], doc2kg, chunks_index,
                                             rr, args.top_k, use_tpt=False)
            ctx = KG.naive_reorder(organized, chunks_index)
            docs = [{'text': t} for _, t in ctx]
            text, meta = await eval_common.run_static_rag(engine, tokenizer, docs, sample['question'],
                                                          t_user, stop=STOP, split_fn=split_fn)
        else:  # ours = seed (rough) prefill + KG-expansion (refined) stream-inject
            seed_ids = set(n['id'] for n in seed)
            if os.environ.get('GRAPHRAG_OVERLAP_RERANK') == '1':
                # ★ Phase 1 REAL streaming: prefill ALL seed IMMEDIATELY (TTFT → baseline),
                # run the expensive expand+rerank INSIDE the async producer via
                # asyncio.to_thread so it OVERLAPS the decode; inject D'=organized−seed when
                # the rerank finishes. Cannot prune seed here (organized unknown at prefill) —
                # Phase 2 (GRAPHRAG_MASK_DROPPED_SEED) masks the rerank-dropped seed instead.
                # Idea 1 (GRAPHRAG_PREFILL_K=N): prefill only the top-N highest-cosine seed
                # (seed is score-sorted) instead of ALL. The low-cosine seed most likely to be
                # pruned by the rerank are NEVER prefilled → no noise, no mask needed. Inject =
                # organized MINUS the prefilled ids, so ours total ≈ organized = static content.
                # Default 0 = prefill all seed (original overlap behavior). Note: kg_expand still
                # uses the FULL seed for expansion (same candidate set as static) — only the
                # PREFILL subset shrinks.
                _pk = int(os.environ.get('GRAPHRAG_PREFILL_K', '0'))
                _prefill = seed[:_pk] if _pk > 0 else seed
                _prefill_ids = set(n['id'] for n in _prefill)
                d_docs = [{'text': t} for _, t in KG.naive_reorder([n['id'] for n in _prefill], chunks_index)]
                _q = sample['question']
                async def _producer(_pf=_prefill_ids):
                    expanded = await asyncio.to_thread(
                        KG.kg_expand, seed, doc2kg, ents, chunks_index, 'hotpot', args.hops)
                    organized, _, _ = await asyncio.to_thread(
                        KG.kg_organize, expanded, _q, doc2kg, chunks_index, rr, args.top_k, False, 'hotpot')
                    dp = [{'doc_id': nid, 'text': chunks_index[e][k]}
                          for nid in organized if nid not in _pf
                          for e, k in [KG.pid(nid, 'hotpot')]]
                    if dp:
                        yield dp
                text, dp_ids, meta = await eval_common.run_masked_pad_streaming_inject(
                    engine, tokenizer, d_docs, sample['question'], _producer(), t_user,
                    stop=STOP, split_fn=split_fn)
                docs = d_docs + [{'doc_id': i} for i in dp_ids]      # n_ctx = seed + injected
            else:
                expanded = KG.kg_expand(seed, doc2kg, ents, chunks_index, hops=args.hops)
                organized, _, _ = KG.kg_organize(expanded, sample['question'], doc2kg, chunks_index,
                                                 rr, args.top_k, use_tpt=False)
                # GRAPHRAG_PRUNE_SEED=1: prefill only seed that SURVIVED rerank (quality-ceiling
                # test; needs organized BEFORE prefill → no streaming benefit, not production).
                if os.environ.get('GRAPHRAG_PRUNE_SEED') == '1':
                    _keep = [nid for nid in organized if nid in seed_ids]   # survivors, organized order
                    d_docs = [{'text': t} for _, t in KG.naive_reorder(_keep, chunks_index)]
                else:
                    d_docs = [{'text': t} for _, t in KG.naive_reorder([n['id'] for n in seed], chunks_index)]
                dprime = []                                     # organized MINUS seed, in rerank order
                for nid in organized:
                    if nid not in seed_ids:
                        e, k = KG.pid(nid, 'hotpot'); dprime.append({'doc_id': nid, 'text': chunks_index[e][k]})
                async def _producer(dp=dprime):
                    if dp:
                        yield dp                                # all D' at once (pre-computed)
                text, dp_ids, meta = await eval_common.run_masked_pad_streaming_inject(
                    engine, tokenizer, d_docs, sample['question'], _producer(), t_user,
                    stop=STOP, split_fn=split_fn)
                docs = d_docs + dprime
        pred = extract_answer(text)
        f1, p, r = f1_score(pred, sample['answer'])
        em = em_score(pred, sample['answer'])
        f1s.append(f1); ems.append(em)
        saver.write(json.dumps({'idx': qi, '_id': sample['_id'], 'question': sample['question'],
                                'gold': sample['answer'], 'pred': pred, 'raw': text[:300],
                                'f1': f1, 'em': em, 'method': args.method,
                                'user_ttft_ms': meta.get('user_ttft_ms'),
                                'total_gen_ms': meta.get('total_gen_ms'),
                                'n_ctx': len(docs)}) + '\n')
        saver.flush()
        if (qi + 1) % 20 == 0:
            print(f'  [{qi+1}/{len(data)}] running F1={sum(f1s)/len(f1s):.3f} EM={sum(ems)/len(ems):.3f}', flush=True)
    saver.close()
    if args.recall_only:
        print(f'\n=== {args.method} RECALL-ONLY on HotpotQA-{args.setting} (hops={args.hops}) '
              f'N={len(recalls)} ===')
        print(f'  gold-passage recall = {sum(recalls)/len(recalls):.4f}  → {out_path}')
        return
    print(f'\n=== {args.method} on HotpotQA-{args.setting} (hops={args.hops}) N={len(data)} ===')
    print(f'  F1={sum(f1s)/len(f1s):.4f}  EM={sum(ems)/len(ems):.4f}  → {out_path}')
    if args.setting == 'fullwiki':
        print('  (KG2RAG paper fullwiki: Semantic 0.528 / KG2RAG 0.631, +0.103)')
    else:
        print('  (KG2RAG paper distractor: Semantic 0.617 / KG2RAG 0.663)')


if __name__ == '__main__':
    asyncio.get_event_loop().run_until_complete(main())
