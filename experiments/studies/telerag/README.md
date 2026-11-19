# telerag — Experiments 8 and 9 (comparison with TeleRAG)

- **Experiment 8** — TeleRAG end to end against Small-context / Full-context / Slipstream.
- **Experiment 9** — Slipstream as a plug-in for TeleRAG: decoding starts when the GPU part of
  TeleRAG's hybrid search finishes, and the records the CPU part finds afterwards are injected
  mid-decode.

Paper setting: Llama-3.1-8B, NQ-open / TriviaQA / HotpotQA (500 questions each), 3 runs, cache
off (single GPU), faiss for the CPU part of the search, Slipstream's answer prompt. The per-question
prefetch is bounded so that TeleRAG's NQ cluster hit rate matches its paper: 22.5% of the index
(93.2%, the H100/H200 point) and 15% (87.3%, the RTX4090 point).

## What is here

| Path | What |
|---|---|
| `telerag_vllm_port.patch` | our changes to 6 files of upstream TeleRAG (Apache-2.0) at commit `7d477ac`: vLLM in place of SGLang, faiss for the CPU search, and the split GPU/CPU search the plug-in needs |
| `overlay/ragacc/vllm_utils.py` | new file: vLLM model loading / generation used by the port |
| `overlay/vllm_e2e/` | new files: `eval_telerag_e2e.py` (TeleRAG driver), `eval_telerag_slipstream.py` (plug-in driver), `run_e2e.sh` (launcher), `convert_faiss_index.py` (index → TeleRAG format), `check_cpu_search.py` / `check_split_search.py` (equivalence checks) |
| `export_telerag_tasks.py` | writes the Experiment 1 questions as TeleRAG task files (`data/telerag_tasks/`) |
| `compare_telerag.py` | Experiment 8 numbers: TTFT and quality of TeleRAG next to the Experiment 1 cells |
| `analyze_teleslip.py` | Experiment 9 numbers: plug-in vs. TeleRAG, and the two controls |

## Setup

```bash
git clone https://github.com/uw-syfi/TeleRAG && cd TeleRAG && git checkout 7d477ac
git apply /path/to/slipstream-release/experiments/studies/telerag/telerag_vllm_port.patch
cp -r /path/to/slipstream-release/experiments/studies/telerag/overlay/* .
```
TeleRAG runs in its own environment with **vanilla vLLM 0.11.0** (the version `vllm-slipstream/`
builds on) plus TeleRAG's requirements; the plug-in (`SYSTEM=teleslip*`) runs in Slipstream's
environment (the modified vLLM). `run_e2e.sh` reads:
`TELERAG_ENV` (TeleRAG env prefix), `SLIPSTREAM_PY` (Slipstream env's python), `SLIPSTREAM_ROOT`
(this release; its `data/` and `results/`), `TELERAG_DATA` (TeleRAG-format indexes), `HF_HOME`.

Data, from the release root (`$TELERAG` = the TeleRAG checkout; the conversion runs in the TeleRAG
environment):
```bash
python experiments/studies/telerag/export_telerag_tasks.py          # data/telerag_tasks/*.jsonl
python $TELERAG/vllm_e2e/convert_faiss_index.py --faiss-index data/faiss_wiki/index.ivf \
       --out-dir $TELERAG_DATA/faiss_wiki
```

## Runs (from the TeleRAG checkout)

```bash
# Experiment 8: TeleRAG at both bounds, and TeleRAG's own baseline (HyDE + CPU faiss)
for B in nq_open triviaqa hotpot_stream; do for R in 1 2 3; do
  GPU=0 BENCH=$B LLM=llama-8b RUN=$R SYSTEM=telerag BOUND=22.5 bash vllm_e2e/run_e2e.sh
  GPU=0 BENCH=$B LLM=llama-8b RUN=$R SYSTEM=telerag BOUND=15   bash vllm_e2e/run_e2e.sh
  GPU=0 BENCH=$B LLM=llama-8b RUN=$R SYSTEM=hyde_faiss          bash vllm_e2e/run_e2e.sh
done; done
# Experiment 9: the plug-in at both bounds (controls: SYSTEM=teleslip_noinj / teleslip_wait)
GPU=0 BENCH=triviaqa LLM=llama-8b RUN=1 SYSTEM=teleslip BOUND=22.5 bash vllm_e2e/run_e2e.sh
```
Results go to `$SLIPSTREAM_ROOT/results/telerag_e2e_<llm>{,_run2,_run3}/<bench>__<system>.jsonl`.

## Numbers (from the release root)

```bash
python experiments/studies/telerag/compare_telerag.py --llm llama-8b --benches nq_open triviaqa hotpot_stream
python experiments/studies/telerag/analyze_teleslip.py --runs 1 2 3
```
Both score TeleRAG's answers with the Experiment 1 scorers and read the Small-context /
Full-context / Slipstream cells from the Experiment 1 results.
