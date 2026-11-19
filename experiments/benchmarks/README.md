# benchmarks — the eval drivers

One entry per benchmark; each runs the three methods (Small-context / Full-context / Slipstream)
and writes **per-query `.jsonl`**. They form an import web (`eval_agent → eval_piperag_hotpot →
eval_piperag_genq`, `eval_graphrag → kg2rag_retrieval`) so they live together; the studies reuse
them via different configs / CLI args.

| File | Benchmark / role |
|---|---|
| `eval_nq.py` · `eval_triviaqa.py` · `eval_asqa.py` · `eval_hotpot_stream.py` · `eval_mtrag_stream.py` | Standard-RAG eval drivers (NQ · TriviaQA · ASQA · HotpotQA · MTRAG); `eval_hotpot_stream.py --bench bamboogle` runs Bamboogle |
| `eval_topiocqa.py` | TopiOCQA (multi-round, history-aware retrieval with `SKIPPAD_CONV_RETRIEVAL=1`); also runs PipeRAG / PipeRAG+Slipstream for Experiment 6 |
| `eval_agent.py` | Agentic eval driver (ReAct over HotpotQA-fullwiki) |
| `eval_graphrag.py` | GraphRAG (KG2RAG) eval driver |
| `eval_piperag_genq.py` · `eval_piperag_hotpot.py` | gen-as-query drivers (RETRO / PipeRAG comparison) |

**Not eval drivers** (support the GraphRAG one):
| File | Role |
|---|---|
| `kg2rag_build_kg.py` | one-time **preprocessing** — builds the knowledge graph (LLM triplet extraction) |
| `kg2rag_retrieval.py` | **library** — KG-enhanced retrieval, imported by `eval_graphrag.py` (not run directly) |
