# Slipstream: Pipelined Query Processing for Retrieval-Augmented Generation over Vector Databases

**Paper:** Slipstream: Pipelined Query Processing for Retrieval-Augmented Generation over Vector Databases (SIGMOD 2027) · [PDF](paper/Slipstream.pdf)

**Authors:** Yichen Liu, Caiwen Ding, Chang Ge (University of Minnesota)

This repository contains the source code and experiment scripts for reproducing the results in our SIGMOD 2027 paper.

---

## Abstract

Retrieval-augmented generation (RAG) is a heterogeneous query-processing pipeline in which approximate nearest-neighbor search over a vector database supplies records to a decoder-only large language model. Current systems place a blocking boundary between retrieval and generation: retrieval must complete before prefill and decoding begin. This serialized execution underutilizes the CPU and GPU and forces a choice between low-latency small-context execution and higher-quality full-context execution.

We present Slipstream, which pipelines retrieval and generation within a single RAG request. Slipstream starts generation from the small-context result, resumes the same ANN search during decoding, and streams additional records into the in-flight generation. A budget-driven policy coordinates the two subsystems using logical search progress. Across standard RAG, GraphRAG, and agentic workloads, five LLMs, and four ANN index families, Slipstream reduces latency over full-context execution by 1.1–4.5× while recovering, on average, 83% of the answer-quality gap between small-context and full-context execution.

---

## Overview

**Slipstream overlaps retrieval and generation *within a single RAG request*.**

- **Two subsystems.** CPU **retrieval** (approximate-nearest-neighbor search over a vector index)
  and GPU **generation** (a decoder-only LLM).
- **Problem.** Conventional RAG runs them serially — retrieve to completion, *then* generate — so
  the CPU or the GPU sits idle for much of each request.
- **Idea.** Make one ANN search *resumable* → retrieval **streams** newly-found records while
  generation is in flight; modify the serving engine to **inject** them into an in-flight decode
  with no re-prefill.
- **Result.** Retrieval and generation run concurrently, cutting end-to-end latency.

Slipstream modifies each subsystem from the inside:

| Paper component | Where it lives in this release |
|---|---|
| **§4.1 Streaming retrieval** — one resumable ANN search that emits its top-*K* incrementally, widening its budget `b_low → b_high` while reusing (not recomputing) prior work | `slipstream/` — the per-index-family resumable state machines |
| **§4.2 Mid-decode context integration** — admit retrieved docs into an in-flight decode via a reserved `[D][PAD][Q]` layout, RoPE-lossless, no re-prefill | `vllm-slipstream/` — the modified vLLM (`v1/kv_injection.py` + `v1/worker/gpu_model_runner.py`); driven by `slipstream/eval_common.py` |
| **§4.3 Periodic injection** — emit one `D'` chunk per fixed search-budget step `Δb`, coordinating the two subsystems under heterogeneous rates | `slipstream/eval_common.py` (emission cadence) + the per-benchmark drivers |

Terminology used in the paper and figures: **Small-context** (cheap `b_low` retrieval) ·
**Full-context** (expensive `b_high` retrieval) · **Slipstream** (our streamed method).

---

## Repository layout

```
slipstream-release/
├── env.sh                  # source this: puts slipstream/ + experiments/ on PYTHONPATH
├── vllm-slipstream/        # PART 1 — the modified vLLM (source tree; buildable; import name stays `vllm`)
│   └── SLIPSTREAM_CHANGES/ # exactly what we changed vs upstream: 8-file diff + slipstream.patch
├── slipstream/             # PART 2 — the core method (a flat import namespace)
│   ├── hnsw_streaming.py        # HNSW resumable graph walk (native efSearch) + faiss view builder
│   ├── annoy_walk.py            # Annoy .bin tree-walk state machine (true incremental)
│   ├── annoy_streaming.py       # Annoy resumable streaming state
│   ├── lsh_streaming.py         # LSH resumable multi-table streaming state
│   ├── flat_streaming.py        # Flat/brute resumable partition scan
│   ├── ivf_retrieval.py         # IVF/FAISS retrieval: one-shot + resumable streaming (the shared retrieval layer)
│   ├── eval_common.py           # THE shared harness: run_masked_pad_streaming_inject, [D][PAD][Q] split, periodic emission
│   ├── eval_short_qa_common.py  # shared EM/F1 + CoT-answer extraction
│   └── util_sampler.py          # measurement only: CPU/GPU utilization over the generation window (Exp. 17)
└── experiments/            # PART 3 — reproduce the paper (see experiments/README)
    ├── benchmarks/         # all eval drivers (shared import web; one per benchmark)
    ├── index_build/        # build the ANN indexes / corpora the drivers read
    ├── runners/            # config-driven launcher (run_exp.py) + aggregate → CSV
    ├── analysis/           # benchmark-agnostic result tools (report, quality judge)
    ├── configs/            # per-benchmark retrieval budgets K/K' (YAML = ground truth)
    └── studies/            # dedicated code per paper experiment (see experiments/studies/README):
        ├── cross-index/  precision/  replay/  piperag/  telerag/
        ├── overhead/  load-balance/  db-scaling/  rope-shift/
        └── sensitivity/  ablation/                                       # README-only (drivers + config)
```

---

## `vllm-slipstream` vs. upstream vLLM

Slipstream's serving-engine change is **8 files, +2162 / −4 lines** over the upstream base
(`vllm-slipstream/SLIPSTREAM_CHANGES/` has the full patch + changed-file summary). The substance:

- **`vllm/v1/kv_injection.py`** (new, 231 lines) — the external-KV-block injection primitive.
- **`vllm/v1/worker/gpu_model_runner.py`** (+1384) — SkipPAD reserved-padding prefill, the
  mid-decode injection into reserved PAD slots, shadow-attend-D, and the O(1) decode fast path.
- **`vllm/v1/engine/core.py`** (+396) + `core_client.py`, `sched/scheduler.py`, `sched/output.py`,
  `request.py`, `engine/__init__.py` — the request/scheduler plumbing that carries injections.

Build it like any vLLM source checkout (see `vllm-slipstream/README.md`); it is a drop-in replacement
for the stock engine.

---

## Implementation provenance

- **vLLM** — `vllm-slipstream/` is the upstream vLLM source tree vendored unchanged, plus our
  additions. `vllm-slipstream/SLIPSTREAM_CHANGES/slipstream.patch` is the exact diff against the
  upstream base commit (8 files, +2162 / −4); the import name stays `vllm`.
- **One shared harness — methods are flags, not forks.** The three methods (Small-context /
  Full-context / Slipstream) and the paper's ablations (`wo_attn`, `wo_stream`) are the *same*
  drivers run under different env/config, defined in `experiments/configs/methods.yaml`; the
  baseline branches do not modify the method logic. In the core code each option is tagged
  `[★ADOPTED]` / `[⊘ABLATION]` / `[✗DEV-ONLY]`, so what the paper system actually runs is explicit.
- **Faithful ports** — the GraphRAG (KG2RAG) and PipeRAG comparison drivers are faithful ports of
  the respective methods' specifications; the streaming-retrieval state machines wrap the standard
  FAISS / Annoy / LSH libraries and change only the search-resumption logic.
- **TeleRAG** — the comparison runs upstream TeleRAG (Apache-2.0) on vanilla vLLM 0.11.0 instead
  of SGLang: `experiments/studies/telerag/` ships our changes as a patch against upstream commit
  `7d477ac` plus the new driver files, not TeleRAG itself.

---

## Setup

1. **Build & install the modified vLLM** — the same source build as upstream vLLM (compiles CUDA
   kernels; needs a CUDA toolchain + a compatible GPU). It installs under the import name `vllm`
   and pulls in `torch` / `transformers`:
   ```bash
   pip install -e vllm-slipstream/
   ```
2. **Retrieval + evaluation dependencies** — a separate list from vLLM (no `torch` /
   `transformers` here; those come in with the vLLM install above):
   ```bash
   pip install -r requirements.txt
   ```
   Rebuilding indexes from Milvus via `experiments/index_build/` additionally needs
   `pip install pymilvus` — not required to run the evals against a prebuilt FAISS index.
3. **Put the code on `PYTHONPATH`.** `slipstream/` and `experiments/benchmarks/` must both be
   importable — modules reference each other by bare name (`import eval_common`), not by package
   path. `source env.sh` sets this up:
   ```bash
   source env.sh
   ```

## Running

```bash
source env.sh                       # PYTHONPATH for slipstream/ + experiments/
# a per-benchmark eval (needs the built vLLM engine + a prebuilt index; see caveats)
python experiments/benchmarks/eval_nq.py --help
# (result numbers are reported in the paper; raw results are not shipped — see caveats)
```

## Experiments

The paper's eighteen experiments map to code as follows. Methods are selected via
`experiments/configs/methods.yaml`; the matrix experiments run through `runners/run_exp.py`, the
rest are standalone under `experiments/studies/` (see `experiments/README.md`).

| Paper experiment | Reproduce with |
|---|---|
| **1** — Across LLMs (main comparison; 5 LLMs incl. Mistral-Large-2, Standard-RAG benchmarks incl. Bamboogle and TopiOCQA, agent, GraphRAG) | `run_exp.py configs/main.yaml` → the `benchmarks/eval_*` drivers |
| **2** — Across index families | `run_exp.py configs/cross_index.yaml`; aggregate via `studies/cross-index/` |
| **3** — Recall and precision of the streamed records | `studies/precision/compute_recall_precision_curves.py --gold oneshot` |
| **4** — Effect of precision on answer quality | `studies/replay/` (arm `clean --gold oneshot`) → `build_noise_ablation_latex.py --gold oneshot` |
| **5** — Cardinality of the streamed records | `studies/replay/build_inject_count_latex.py`; controls: arms `cap` / `static_same` → `build_budget_latex.py` |
| **6** — Multi-round QA task (vs. PipeRAG) | `benchmarks/eval_mtrag_stream.py`, `benchmarks/eval_topiocqa.py` (methods `ours` / `piperag` / `piperag_slip`, prefix caching off); TopiOCQA: `studies/piperag/run_topiocqa_table8.sh` |
| **7** — Periodic-retrieval, generation-as-query (HotpotQA, Bamboogle) | `benchmarks/eval_piperag_{genq,hotpot}.py` (`--bench bamboogle`); analysis in `studies/piperag/` |
| **8** — End-to-end comparison with TeleRAG | `studies/telerag/` (`SYSTEM=telerag` / `hyde_faiss`) → `compare_telerag.py` |
| **9** — Slipstream as a plug-in for TeleRAG | `studies/telerag/` (`SYSTEM=teleslip`, controls `teleslip_noinj` / `teleslip_wait`) → `analyze_teleslip.py` |
| **10** — Ablating **mid-decode context integration** (`w/o integ`) | method `wo_attn` in `methods.yaml` via `run_exp`; see `studies/ablation/` |
| **11** — Ablating **periodic injection** | method `wo_stream` in `methods.yaml` via `run_exp`; see `studies/ablation/` |
| **12** — Delivery order (H1) | `studies/replay/` (arms `orig` / `sorted` / `random`) → `build_order_ablation_latex.py` |
| **13** — Injection timing (H2) | `studies/replay/` (`--delay-tokens`) → `build_timing_ablation_latex.py` |
| **14** — Streaming-retrieval overhead | `studies/overhead/streaming_overhead.py` |
| **15** — Injection overhead | derived from the Experiment-1 runs (per-token decode timing); the padding-memory table has no separate script |
| **16** — Sensitivity study | `studies/sensitivity/sweep.sh` |
| **17** — CPU–GPU utilization | `studies/load-balance/run_util_sweep.sh` → `util_summary.py` |
| **18** — Scaling with datastore size | `studies/db-scaling/build_downsampled_corpus.py` + `run_exp` |

The RoPE-shift justification table (design §, not a numbered experiment) is `studies/rope-shift/rope_shift.py`.

## Caveats / what is NOT included
- **No data, indexes, or results.** The corpora (`faiss_wiki`, ALCE, …), prebuilt ANN
  indexes, and result files (per-query `.jsonl` and the aggregated CSV/JSON) live outside this
  release — the paper reports the numbers. Shipped instead: the retrieval-budget configs under
  `experiments/configs/*.yaml` (the ground-truth experiment definitions). The figure/plot-generation
  code is also intentionally not shipped (this is a code release).
- **Paths are currently absolute** to the original research environment
  (`/path/to/RAG/data/...`). Adjust them (or symlink a data root) before
  running the drivers.
- **Datasets** are the public releases: Bamboogle is loaded from the Hugging Face hub
  (`chiayewken/bamboogle`); TopiOCQA's dev split is expected at `data/topiocqa/topiocqa_valid.jsonl`.
- **TeleRAG** (Experiments 8–9) needs an upstream TeleRAG checkout and its own environment with
  vanilla vLLM 0.11.0; see `experiments/studies/telerag/README.md`.
- **The earlier offline-KV / Milvus lineage is intentionally omitted** — the released code is
  the streaming (Branch-4) method described in the paper. It does not depend on that lineage.
