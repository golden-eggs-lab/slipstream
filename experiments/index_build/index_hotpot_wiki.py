"""
Index HotpotQA Wikipedia intro paragraphs into Milvus.

Data source: ParthMandaliya/hotpotqa-wiki (5.49M articles, streaming)
Indexing unit: intro paragraph per article (text[1] = first real paragraph)
Embedding: BAAI/bge-large-en-v1.5 (1024d, same as MTRAG)
Collection: hotpotqa_wiki

Usage:
    python scripts/index_hotpot_wiki.py --max-articles 500000
    python scripts/index_hotpot_wiki.py                          # full 5.49M
"""
import argparse, glob, itertools, math, re, time

import pandas as pd
from pymilvus import MilvusClient, DataType, CollectionSchema, FieldSchema
from pymilvus.milvus_client.index import IndexParams
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-large-en-v1.5"
MILVUS_URI  = "http://localhost:19530"
COLLECTION  = "hotpotqa_wiki"
EMBED_DIM   = 1024
BATCH_SIZE  = 256

_TAG_RE = re.compile(r'<[^>]+>')


def strip_html(s: str) -> str:
    return _TAG_RE.sub('', s)


def extract_intro(article: dict) -> tuple[str, str] | None:
    """Return (title, intro_text) or None if no intro paragraph."""
    title = article.get("title", "").strip()
    text = article.get("text")
    if not title or not text or len(text) < 2:
        return None
    # text[0] = title paragraph, text[1] = intro paragraph (list of sentences)
    intro_sents = text[1]
    if not intro_sents:
        return None
    intro = " ".join(strip_html(s) for s in intro_sents).strip()
    if len(intro) < 20:  # skip stub articles
        return None
    return title, intro


def create_collection(mc: MilvusClient):
    """Create Milvus collection for HotpotQA wiki if not exists."""
    if mc.has_collection(COLLECTION):
        print(f"Collection '{COLLECTION}' already exists. Drop it first with --recreate.")
        return False

    schema = CollectionSchema(fields=[
        FieldSchema("id", DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema("doc_id", DataType.VARCHAR, max_length=512),
        FieldSchema("title", DataType.VARCHAR, max_length=512),
        FieldSchema("text", DataType.VARCHAR, max_length=8192),
        FieldSchema("vector", DataType.FLOAT_VECTOR, dim=EMBED_DIM),
    ])
    mc.create_collection(collection_name=COLLECTION, schema=schema)
    index_params = IndexParams()
    index_params.add_index(
        field_name="vector",
        index_type="IVF_FLAT",
        metric_type="COSINE",
        params={"nlist": 1024},
    )
    mc.create_index(collection_name=COLLECTION, index_params=index_params)
    print(f"Created collection '{COLLECTION}' with IVF_FLAT index.")
    return True


def batched(iterable, n):
    it = iter(iterable)
    while True:
        batch = list(itertools.islice(it, n))
        if not batch:
            break
        yield batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-articles", type=int, default=None,
                   help="Limit number of articles to index (default: all ~5.49M)")
    p.add_argument("--recreate", action="store_true",
                   help="Drop and recreate collection if it exists")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--num-shards", type=int, default=1,
                   help="Total number of parallel shards (for multi-GPU indexing)")
    p.add_argument("--shard-index", type=int, default=0,
                   help="Which shard this process handles (0-indexed)")
    args = p.parse_args()

    mc = MilvusClient(uri=MILVUS_URI)

    if args.recreate and mc.has_collection(COLLECTION):
        mc.drop_collection(COLLECTION)
        print(f"Dropped existing collection '{COLLECTION}'.")

    # Only shard 0 creates the collection; other shards wait for it to exist
    if args.shard_index == 0:
        if not create_collection(mc):
            if not args.recreate:
                return
    else:
        import time as _time
        for _ in range(30):
            if mc.has_collection(COLLECTION):
                break
            print(f"[shard {args.shard_index}] Waiting for collection to be created...")
            _time.sleep(2)

    print(f"Loading encoder: {EMBED_MODEL}")
    encoder = SentenceTransformer(EMBED_MODEL)

    shard_info = f" (shard {args.shard_index}/{args.num_shards})" if args.num_shards > 1 else ""
    local_path = "/path/to/hf_datasets/hotpotqa-wiki"
    all_files = sorted(glob.glob(f"{local_path}/train/*.parquet"))
    if args.num_shards > 1:
        chunk = math.ceil(len(all_files) / args.num_shards)
        start = args.shard_index * chunk
        shard_files = all_files[start: start + chunk]
    else:
        shard_files = all_files
    print(f"Loading {len(shard_files)}/{len(all_files)} parquet files...{shard_info}")

    total = 0
    indexed = 0
    skipped = 0
    last_print = 0
    PRINT_INTERVAL = args.batch_size * 10
    t0 = time.time()

    for file_idx, file_path in enumerate(shard_files):
        print(f"  [File {file_idx+1}/{len(shard_files)}] {file_path.split('/')[-1]}", flush=True)
        # article field: clean full text, paragraphs separated by \n
        # Much faster to read than nested text column (LIST<LIST<STRING>>)
        df = pd.read_parquet(file_path, columns=["title", "article"])
        rows = df.itertuples(index=False, name=None)

        for batch_rows in batched(rows, args.batch_size):
            entries = []
            for title, article in batch_rows:
                total += 1
                if args.max_articles and total > args.max_articles:
                    break
                if not article or not isinstance(article, str):
                    skipped += 1
                    continue
                # First paragraph = intro paragraph
                intro = article.split('\n')[0].strip()
                if len(intro) < 20:
                    skipped += 1
                    continue
                entries.append((str(title), intro))

            if not entries:
                if args.max_articles and total > args.max_articles:
                    break
                continue

            titles, texts_batch = zip(*entries)

            # Encode
            embeddings = encoder.encode(list(texts_batch), normalize_embeddings=True,
                                        show_progress_bar=False, batch_size=256)

            # Insert into Milvus
            data = [{"doc_id": t, "title": t, "text": tx[:8000], "vector": emb.tolist()}
                    for t, tx, emb in zip(titles, texts_batch, embeddings)]
            mc.insert(collection_name=COLLECTION, data=data)
            indexed += len(data)

            if indexed - last_print >= PRINT_INTERVAL or (args.max_articles and total >= args.max_articles):
                last_print = indexed
                elapsed = time.time() - t0
                rate = indexed / elapsed if elapsed > 0 else 0
                print(f"  [{indexed:,} indexed / {total:,} seen / {skipped:,} skipped] "
                      f"{rate:.0f} articles/s  ({elapsed:.0f}s)", flush=True)

            if args.max_articles and total >= args.max_articles:
                break

        if args.max_articles and total >= args.max_articles:
            break

    elapsed = time.time() - t0
    print(f"\nDone. Indexed {indexed:,} articles out of {total:,} seen "
          f"({skipped:,} skipped) in {elapsed:.0f}s.")
    print(f"Collection: {COLLECTION}")

    # Load collection for search
    mc.load_collection(COLLECTION)
    stats = mc.get_collection_stats(COLLECTION)
    print(f"Collection stats: {stats}")


if __name__ == "__main__":
    main()
