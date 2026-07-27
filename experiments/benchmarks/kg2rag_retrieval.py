#!/usr/bin/env python
"""
GraphRAG (KG2RAG) — STEP 2: faithful PORT of KG2RAG's KG-enhanced retrieval into plain
python (no llama_index / FlagEmbedding), so it can drive our vllm+SkipPAD streaming.
Dataset-aware: hotpotqa (chunk=sentence, id=ent##seq) + musique (chunk=paragraph, id=idx##ent##seq).

Ports (dataset branches mirror kg_rag_distractor.py + kg_post_processor.py):
  - seed retrieval (Eq 2): mxbai-embed-large cosine top-k over chunks.
  - kg_expand      (KGRetrievePostProcessor, Eq 3-5): seed → 1-hop neighbour entities → their chunks.
  - kg_organize    (GraphFilterPostProcessor, Eq 6-8): MultiGraph → conn comps → MST → bge-reranker → greedy top-k.
  - naive_reorder  (NaivePostprocessor): entity-group + prefix-strip + newlines.

Smoke:  python scripts/kg2rag_retrieval.py --dataset hotpot  --n 3
        python scripts/kg2rag_retrieval.py --dataset musique --n 3
"""
import os, json, glob, string, argparse
import networkx as nx


# ── id helpers (hotpot: ent##seq ; musique: idx##ent##seq, key=idx##seq) ─────
def pid(nid, dataset):
    """node id -> (ent, key) where key indexes doc2kg/chunks_index."""
    if dataset == 'musique':
        idx, ent, seq = nid.split('##'); return ent, f'{idx}##{seq}'
    ent, seq = nid.split('##'); return ent, seq

def mk_id(ent, key, dataset):
    if dataset == 'musique':
        idx, seq = key.split('##'); return f'{idx}##{ent}##{seq}'
    return f'{ent}##{key}'


# ── per-question data structures ────────────────────────────────────────────
def load_sample_kg(sample, kg_source, dataset='hotpot'):
    """Return doc2kg, chunks_index, ents.
    kg_source: hotpot=kgdir (path, per-title json); musique=pre-loaded {ent:{seq:triplets}} dict."""
    doc2kg, chunks_index = {}, {}
    ents = set()
    if dataset == 'hotpot':
        for title, sents in sample['context']:
            safe = title.replace('/', '_')
            chunks_index[title] = {str(i): f'{title}: {s}' for i, s in enumerate(sents)}
            p = os.path.join(kg_source, f'{safe}.json')
            if os.path.exists(p):
                kg = json.load(open(p))
                doc2kg[title] = kg
                for v in kg.values():
                    for h, r, t in v: ents.add(h.strip()); ents.add(t.strip())
    else:  # musique: chunk=paragraph, doc2kg/chunks_index keyed by ent + "idx##seq"
        for ctx in sample['paragraphs']:
            ent, seq, idx = ctx['title'], str(ctx['seq']), str(ctx['idx'])
            key = f'{idx}##{seq}'
            chunks_index.setdefault(ent, {})[key] = f'{ent}: {ctx["paragraph_text"]}'
            if ent in kg_source and seq in kg_source[ent] and len(kg_source[ent][seq]) > 0:
                doc2kg.setdefault(ent, {})[key] = kg_source[ent][seq]
                for h, r, t in kg_source[ent][seq]: ents.add(h.strip()); ents.add(t.strip())
    return doc2kg, chunks_index, ents


# ── seed retrieval (mxbai cosine top-k) ─────────────────────────────────────
def seed_retrieve(query, chunks_index, embedder, top_k, dataset='hotpot'):
    ids, texts = [], []
    for ent, k2txt in chunks_index.items():
        for key, txt in k2txt.items():
            ids.append(mk_id(ent, key, dataset)); texts.append(txt)
    import numpy as np
    qv = embedder.encode([query], normalize_embeddings=True)      # raw query (ollama mxbai, no prompt)
    dv = embedder.encode(texts, normalize_embeddings=True, batch_size=128)
    sims = dv @ qv[0]
    order = sims.argsort()[::-1][:top_k]
    return [{'id': ids[i], 'text': texts[i], 'score': float(sims[i])} for i in order]


# ── expansion (KGRetrievePostProcessor, hops=1) ──────────────────────────────
def kg_expand(nodes, doc2kg, ents, chunks_index, dataset='hotpot', hops=1):
    nodes = [dict(n) for n in nodes]
    top_k = len(nodes)
    retrieved_ids = set(n['id'] for n in nodes)
    retrieved_ents, highly_related_ents = set(), set()
    textid2score, ent_count, ent_score = {}, {}, {}
    for i, node in enumerate(nodes):
        ent, key = pid(node['id'], dataset)
        textid2score[node['id']] = node['score']
        if (i < top_k // 2) and (ent in retrieved_ents): highly_related_ents.add(ent)
        retrieved_ents.add(ent)
        ent_count[ent] = ent_count.get(ent, 0) + 1
        ent_score[ent] = ent_score.get(ent, 0.0) + node['score']
    for e in sorted(ent_count, key=lambda x: ent_score[x] / ent_count[x], reverse=True)[:2]:
        highly_related_ents.add(e)

    additional_ents = set()
    for node in nodes:
        ent, key = pid(node['id'], dataset)
        if ent not in doc2kg or key not in doc2kg[ent]:
            continue
        for h, r, t in doc2kg[ent][key]:
            for e in (h, t):
                if e in ents and e not in retrieved_ents:
                    additional_ents.add(e)
                    ent_count[e] = ent_count.get(e, 0) + 1
                    ent_score[e] = ent_score.get(e, 0.0) + node['score']
    additional_ents |= retrieved_ents

    related_ents = set()
    for _ in range(hops):
        related_ents |= additional_ents
        temp, additional_ents = set(additional_ents), set()
        for ent in temp:
            if ent not in doc2kg or len(doc2kg[ent]) == 0:
                continue
            for key in doc2kg[ent]:
                if len(doc2kg[ent][key]) == 0 or mk_id(ent, key, dataset) in retrieved_ids:
                    continue
                for h, r, t in doc2kg[ent][key]:
                    for e in (h, t):
                        if e in ents and e not in related_ents:
                            additional_ents.add(e)
                            ent_count[e] = ent_count.get(e, 0) + 1
                            ent_score[e] = ent_score.get(e, 0.0) + ent_score[ent] / ent_count[ent]
    related_ents |= additional_ents

    avg_score = sum(n['score'] for n in nodes) / len(nodes)
    retrieved_ents = retrieved_ents - highly_related_ents
    additional_ids = set()
    for ent in (related_ents - retrieved_ents):
        if ent not in chunks_index or len(chunks_index[ent]) == 0 or ent not in doc2kg:
            continue
        for key in chunks_index[ent]:
            cid = mk_id(ent, key, dataset)
            if cid in retrieved_ids:
                continue
            additional_ids.add(cid)
            textid2score[cid] = ((ent_score[ent] + avg_score) / (ent_count[ent] + 1)) if ent in ent_score else 0.0

    added = []
    for cid in additional_ids:
        ent, key = pid(cid, dataset)
        if ent in chunks_index and key in chunks_index[ent]:
            added.append({'id': cid, 'text': chunks_index[ent][key], 'score': textid2score[cid]})
    added.sort(key=lambda x: x['score'], reverse=True)
    return nodes + added


def ngram_overlap(span, sent, n=3):
    while (len(span) < n) or (len(sent) < n): n -= 1
    if n <= 0: return 0.0
    span, sent = span.lower(), sent.lower()
    st = ''.join(t for t in span.split() if t not in string.punctuation)
    nt = ''.join(t for t in sent.split() if t not in string.punctuation)
    ss = set(st[i:i + n] for i in range(len(st) - n + 1))
    ns = set(nt[i:i + n] for i in range(len(nt) - n + 1))
    return float((len(ss & ns) + 0.01) / (len(ss) + 0.01))


# ── organization (GraphFilterPostProcessor) ─────────────────────────────────
def kg_organize(nodes, query, doc2kg, chunks_index, reranker, topk, use_tpt=False, dataset='hotpot'):
    g = nx.MultiGraph()
    ents, rels = set(), set()
    for node in nodes:
        ents.add(pid(node['id'], dataset)[0])
    for node in nodes:
        ent, key = pid(node['id'], dataset)
        if ent not in doc2kg or key not in doc2kg.get(ent, {}) or len(doc2kg[ent][key]) == 0:
            continue
        for h, r, t in doc2kg[ent][key]:
            h, r, t = h.strip(), r.strip(), t.strip()
            ents.add(h); ents.add(t); rels.add(r)
            g.add_edge(h, t, rel=r, source=node['id'], weight=node['score'])

    mentioned_ents = set(e for e in ents if ngram_overlap(e, query) >= 0.90)
    mentioned_rels = set(r for r in rels if ngram_overlap(r, query) >= 0.90)
    for node in nodes:
        ent, key = pid(node['id'], dataset)
        if ent not in doc2kg or key not in doc2kg.get(ent, {}) or len(doc2kg[ent][key]) == 0:
            continue
        for h, r, t in doc2kg[ent][key]:
            if h in mentioned_ents and r in mentioned_rels and t not in mentioned_ents: mentioned_ents.add(t)
            if t in mentioned_ents and r in mentioned_rels and h not in mentioned_ents: mentioned_ents.add(h)
    ml = list(mentioned_ents)
    for i in range(len(ml)):
        for j in range(i + 1, len(ml)):
            if g.has_edge(ml[i], ml[j]) or g.has_edge(ml[j], ml[i]): continue
            g.add_edge(ml[i], ml[j], rel='cooccurrence', source='query', weight=0.0)

    cand_ctxs_lists = []
    for wcc in sorted(nx.connected_components(g), key=len, reverse=True):
        lst = []
        if len(wcc) > 1:
            mst = nx.maximum_spanning_tree(g.subgraph(wcc), weight='weight')
            lst.append([e[2]['source'] for e in mst.edges(data=True) if e[2]['source'] != 'query'])
        else:
            for e in sorted(g.subgraph(wcc).edges(data=True), key=lambda x: x[2]['weight'], reverse=True):
                if e[2]['source'] != 'query': lst.append([e[2]['source']]); break
        cand_ctxs_lists.append(lst)
    cand_ids_lists = [c for lst in cand_ctxs_lists for c in lst]

    cand_strs = []
    for cand_ids in cand_ids_lists:
        s = ''
        for cid in cand_ids:
            ent, key = pid(cid, dataset)
            s += chunks_index[ent][key]
            if use_tpt and ent in doc2kg and key in doc2kg[ent] and len(doc2kg[ent][key]) > 0:
                tpt = ', '.join(f'{h} has/is {r} {t}' for h, r, t in doc2kg[ent][key][:3])
                if tpt: s = f'{s} Relational facts: {tpt}.'
        cand_strs.append(s)

    all_ids = [n['id'] for n in nodes]
    if len(cand_strs) == 0:
        sc = reranker.predict([(query, n['text']) for n in nodes])
        order = sorted(range(len(sc)), key=lambda x: sc[x], reverse=True)
        return [nodes[order[i]]['id'] for i in range(min(topk, len(order)))], [], []

    sc = reranker.predict([(query, cs) for cs in cand_strs])
    order = sorted(range(len(sc)), key=lambda x: sc[x], reverse=True)
    wanted, group_order = [], []
    for seq in order:
        if len(set(wanted) | set(cand_ids_lists[seq])) > topk: break
        wanted = list(set(wanted) | set(cand_ids_lists[seq]))
        group_order.append((cand_ids_lists[seq], float(sc[seq])))
    if len(wanted) < topk // 2:
        cand_nodes = [n for n in nodes if n['id'] not in wanted]
        if cand_nodes:
            sc2 = reranker.predict([(query, n['text']) for n in cand_nodes])
            for k in sorted(range(len(sc2)), key=lambda x: sc2[x], reverse=True):
                if cand_nodes[k]['id'] not in wanted:
                    wanted.append(cand_nodes[k]['id'])
                    if len(wanted) >= topk: break
    ordered_ids = [nid for nid in all_ids if nid in set(wanted)]
    return ordered_ids, group_order, [s for _, s in group_order]


# ── final context formatting (NaivePostprocessor) ───────────────────────────
def naive_reorder(ids, chunks_index, dataset='hotpot'):
    entity_order, items = {}, []
    for nid in ids:
        ent, key = pid(nid, dataset)
        entity_order.setdefault(ent, len(entity_order))
        # ctx_seq: hotpot = int(seq); musique = keep input order (their ctx_seq=i)
        cs = int(key) if dataset == 'hotpot' else len(items)
        items.append((ent, cs, nid, chunks_index[ent][key]))
    items.sort(key=lambda x: (entity_order[x[0]], x[1]))
    out, prev = [], ''
    for i, (ent, cs, nid, text) in enumerate(items):
        t = text[len(ent + ': '):] if prev == ent else text
        if i < len(items) - 1 and items[i + 1][0] != ent: t = t + '\n'
        out.append((nid, t)); prev = ent
    return out


GEN_TEMPLATE = (
    'Context information is below.\n{context_str}\nThink step by step but give a short factoid '
    'answer (as few words as possible) based on the context and your own knowledge.\n'
    'Q: Were Scott Derrickson and Ed Wood of the same nationality?\nA: Yes.\n'
    'Q: Who was born earlier, Emma Bull or Virginia Woolf?\nA: Adeline Virginia Woolf.\n'
    'Q: The arena where the Lewiston Maineiacs played their home games can seat how many people?\nA: 3,677 seated.\n'
    'Q: What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?\nA: Chief of Protocol.\n'
    '---------------------\nQ: {query_str}\nA: '
)


# ── smoke ────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['hotpot', 'musique'], default='hotpot')
    ap.add_argument('--n', type=int, default=3)
    ap.add_argument('--top-k', type=int, default=10)
    ap.add_argument('--hops', type=int, default=1)
    ap.add_argument('--embedder', default='mixedbread-ai/mxbai-embed-large-v1')
    ap.add_argument('--reranker', default='BAAI/bge-reranker-large')
    args = ap.parse_args()
    from sentence_transformers import SentenceTransformer, CrossEncoder
    emb = SentenceTransformer(args.embedder); rr = CrossEncoder(args.reranker)
    use_tpt = (args.dataset == 'musique')
    if args.dataset == 'hotpot':
        data = json.load(open('/path/to/KG2RAG/data/hotpotqa/hotpot_dev_distractor_v1.json'))[:args.n]
        kg_src = 'data/kg2rag/hotpot_distractor/kgs'
        ansf = lambda s: s['answer']; supf = lambda s: sorted(set(x[0] for x in s['supporting_facts']))
    else:
        data = [json.loads(l) for l in open('/path/to/KG2RAG/data/MuSiQue/musique_ans_v1.0_dev_mapped.jsonl')][:args.n]
        kg_src = json.load(open('data/kg2rag/musique/musique_kg.json'))
        ansf = lambda s: s['answer']; supf = lambda s: sorted(set(c['title'] for c in s['paragraphs'] if c.get('is_supporting')))
    for sample in data:
        doc2kg, chunks_index, ents = load_sample_kg(sample, kg_src, args.dataset)
        seed = seed_retrieve(sample['question'], chunks_index, emb, args.top_k, args.dataset)
        expanded = kg_expand(seed, doc2kg, ents, chunks_index, args.dataset, hops=args.hops)
        organized, groups, gs = kg_organize(expanded, sample['question'], doc2kg, chunks_index, rr, args.top_k, use_tpt, args.dataset)
        seed_ids = set(n['id'] for n in seed)
        dprime = [i for i in organized if i not in seed_ids]
        org_ents = set(pid(i, args.dataset)[0] for i in organized)
        sup = set(supf(sample))
        print(f"\nQ: {sample['question'][:65]}  A={ansf(sample)!r}")
        print(f"  seed={len(seed)} expanded={len(expanded)} organized={len(organized)} D'={len(dprime)}  sup_covered={sup & org_ents == sup}")
