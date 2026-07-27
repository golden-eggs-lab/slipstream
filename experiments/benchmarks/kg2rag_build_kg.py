#!/usr/bin/env python
"""
GraphRAG (KG2RAG) — STEP 1: build the knowledge graph by LLM triplet extraction,
faithfully following KG2RAG's preprocess (same few-shot prompt + same filters), via
vllm + Llama-3-8B (batched) instead of ollama llama3:8b.

  --dataset hotpot  : HotpotQA-distractor. Extract PER SENTENCE, cache PER TITLE →
                      data/kg2rag/hotpot_distractor/kgs/{title}.json = {sent_idx: [[h,r,t]]}.
  --dataset musique : MuSiQue. Extract PER PARAGRAPH, key by (title, seq) →
                      single file data/kg2rag/musique/musique_kg.json = {title: {seq: [[h,r,t]]}}.
                      (musique_ans_v1.0_dev_mapped.jsonl already has ctx['seq'].)

ADDITIVE: writes only under data/kg2rag/. Resumable. Output format matches KG2RAG.

Usage:
  python scripts/kg2rag_build_kg.py --dataset hotpot  --n 500
  python scripts/kg2rag_build_kg.py --dataset musique --n 500 --model <llama3-8b>
"""
import os, sys, json, argparse

FEWSHOT = (
    'Extract triplets informative from the text following the examples. Make sure the '
    'triplet texts are only directly from the given text! Complete directly and strictly '
    'following the instructions without any additional words, line break nor space!\n'
    + '-' * 20 +
    '\nText: Scott Derrickson (born July 16, 1966) is an American director, screenwriter and producer.'
    '\nTriplets:<Scott Derrickson##born in##1966>$$<Scott Derrickson##nationality##America>$$'
    '<Scott Derrickson##occupation##director>$$<Scott Derrickson##occupation##screenwriter>$$'
    '<Scott Derrickson##occupation##producer>$$\n' + '-' * 20 +
    '\nText: A Kiss for Corliss is a 1949 American comedy film directed by Richard Wallace and '
    'written by Howard Dimsdale. It stars Shirley Temple in her final starring role as well as her '
    'final film appearance. Shirley Temple was named United States ambassador to Ghana and to '
    'Czechoslovakia and also served as Chief of Protocol of the United States.'
    '\nTriplets:<A Kiss for Corliss##cast member##Shirley Temple>$$<Shirley Temple##served as##Chief of Protocol>$$\n'
    + '-' * 20 + '\nText: {ctx}\nTriplets:'
)
BAD = ('no ', 'No ', 'unknown', 'Unknown', 'null', 'Null', 'NULL', 'NO')


def parse_triplets(resp, ctx):
    out = set()
    for tt in resp.split('$$'):
        if len(tt) <= 6:
            continue
        tt = tt.strip()
        if tt.startswith('<'): tt = tt[1:]
        if tt.endswith('>'): tt = tt[:-1]
        toks = tt.split('##')
        if len(toks) != 3:
            continue
        h, r, t = toks[0].strip(), toks[1].strip(), toks[2].strip()
        if any(b in h for b in BAD) or any(b in t for b in BAD) or ('NO' in r):
            continue
        if h == t:
            continue
        if (r not in ctx) and (t not in ctx):
            continue
        out.add((h, r, t))
    return [[h, r, t] for (h, r, t) in out]


def vllm_extract(jobs, model, max_model_len, gpu_mem):
    """jobs: list of ctx-text strings → list of triplet-lists (parallel)."""
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, dtype='float16', gpu_memory_utilization=gpu_mem,
              max_model_len=max_model_len, tensor_parallel_size=1)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{'role': 'user', 'content': FEWSHOT.format(ctx=c)}],
                                       tokenize=False, add_generation_prompt=True) for c in jobs]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=512))
    return [parse_triplets(o.outputs[0].text, c) for o, c in zip(outs, jobs)]


def build_hotpot(args):
    from tqdm import tqdm
    out_dir = 'data/kg2rag/hotpot_distractor/kgs'
    os.makedirs(out_dir, exist_ok=True)
    data = json.load(open(args.data))
    if args.n: data = data[:args.n]
    title_sents = {}
    for sample in data:
        for title, sents in sample['context']:
            safe = title.replace('/', '_')
            if title in title_sents or os.path.exists(os.path.join(out_dir, f'{safe}.json')):
                continue
            title_sents[title] = sents
    print(f'{len(data)} questions → {len(title_sents)} NEW titles', flush=True)
    if not title_sents:
        print('all cached.'); return
    jobs, meta = [], []
    for title, sents in title_sents.items():
        for i, s in enumerate(sents):
            jobs.append(s if i == 0 else f'{title}: {s}'); meta.append((title, i))
    print(f'{len(jobs)} sentences to extract', flush=True)
    trips = vllm_extract(jobs, args.model, args.max_model_len, args.gpu_mem)
    kg = {}
    for (title, i), tr in zip(meta, trips):
        if tr: kg.setdefault(title, {})[i] = tr
    n_trip = 0
    for title in title_sents:
        safe = title.replace('/', '_')
        json.dump(kg.get(title, {}), open(os.path.join(out_dir, f'{safe}.json'), 'w'))
        n_trip += sum(len(v) for v in kg.get(title, {}).values())
    print(f'DONE hotpot: {len(kg)} titles w/ triplets, {n_trip} triplets → {out_dir}', flush=True)


def build_musique(args):
    out_dir = 'data/kg2rag/musique'
    os.makedirs(out_dir, exist_ok=True)
    kg_path = os.path.join(out_dir, 'musique_kg.json')
    existing = json.load(open(kg_path)) if os.path.exists(kg_path) else {}
    data = [json.loads(l) for l in open(args.data)]
    if args.n: data = data[:args.n]
    # collect unique (title, seq) → paragraph_text, skipping already-extracted
    seen, jobs, meta = set(), [], []
    for row in data:
        for ctx in row['paragraphs']:
            ent, seq, text = ctx['title'], str(ctx['seq']), ctx['paragraph_text']
            k = (ent, seq)
            if k in seen or (ent in existing and seq in existing[ent]):
                continue
            seen.add(k); jobs.append(text); meta.append((ent, seq))
    print(f'{len(data)} questions → {len(jobs)} NEW (title,seq) paragraphs to extract', flush=True)
    if not jobs:
        print('all cached.'); return
    trips = vllm_extract(jobs, args.model, args.max_model_len, args.gpu_mem)
    kg = existing
    n_new = 0
    for (ent, seq), tr in zip(meta, trips):
        if tr:
            kg.setdefault(ent, {})[seq] = tr; n_new += len(tr)
    json.dump(kg, open(kg_path, 'w'))
    print(f'DONE musique: {len(kg)} titles, +{n_new} new triplets → {kg_path}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['hotpot', 'musique'], default='hotpot')
    ap.add_argument('--data', default=None)
    ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--model', default='/path/to/hf_cache/hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2')
    ap.add_argument('--max-model-len', type=int, default=4096)
    ap.add_argument('--gpu-mem', type=float, default=0.85)
    args = ap.parse_args()
    if args.dataset == 'hotpot':
        args.data = args.data or '/path/to/KG2RAG/data/hotpotqa/hotpot_dev_distractor_v1.json'
        build_hotpot(args)
    else:
        args.data = args.data or '/path/to/KG2RAG/data/MuSiQue/musique_ans_v1.0_dev_mapped.jsonl'
        build_musique(args)
    print('=== build_exp7... err, kg build DONE ===', flush=True)
