# slipstream/ — core method (a flat import namespace)

The reusable library that implements Slipstream's retrieval side and its injection client.
Everything here is imported by bare module name; keep the directory flat.

### §4.1 Streaming retrieval — one *resumable* ANN search per index family

Each module keeps a small state on top of an existing ANN index so a search can pause at
budget `b_i`, emit its top-*K*, then **resume** and widen toward `b_high`, reusing the
traversal frontier + already-scored candidates instead of re-searching. The three retained
structures per family (traversal state · scored-candidate cache · running top-`(K+K')`):

| Module | Family | Budget knob | Traversal state / scored cache |
|---|---|---|---|
| `ivf_retrieval.py` | IVF-PQ (FAISS) | `nprobe` | ordered cluster list + `last_nprobe` cursor; candidate heap `best` |
| `hnsw_streaming.py` | HNSW graph | `efSearch` | `frontier` min-heap + `visited` set; `pool` (candidate+result queues) |
| `annoy_walk.py` | Annoy trees | `search_k` | persistent priority queue `h` over tree nodes + `scored` set; `best` |
| `annoy_streaming.py` | Annoy (lib) | `search_k` | resumable re-rank over library search |
| `lsh_streaming.py` | LSH tables | `n_probes` | `tables_checked` cursor over buckets; `candidates` set |
| `flat_streaming.py` | Flat/brute | partition | scan cursor; running top-`(K+K')` |

`hnsw_streaming.build_hnsw_views` is a shared hub used by every driver to build the FAISS
views; `annoy/lsh/flat_streaming` reuse `open_hnsw_with_views` from it.

### §4.2/§4.3 Injection client + shared harness

- **`eval_common.py`** — the harness every benchmark driver calls: `run_masked_pad_streaming_inject`
  (drives the modified vLLM's mid-decode injection), `_split_rag_prompt` (the `[D][PAD][Q]`
  layout), the **periodic emission cadence** (`§4.3`, one `D'` per `Δb`), metrics, and a
  resumable JSONL writer.
- **`eval_short_qa_common.py`** — shared EM / token-F1 + CoT-answer extraction for the short-QA
  benchmarks (NQ / TriviaQA / MTRAG).
- **`util_sampler.py`** — measurement only (Experiment 17): with `SKIPPAD_UTIL_SAMPLE=1`,
  `run_masked_pad_streaming_inject` adds the CPU time of the streaming search and NVML GPU
  utilization over each request's generation window to its timings. Off by default.

The actual KV-injection kernels live in `../vllm/` (`v1/kv_injection.py`,
`v1/worker/gpu_model_runner.py`); this directory is the CPU-side + client half.
