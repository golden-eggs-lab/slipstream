#!/bin/bash
# TeleRAG (HyDE + lookahead prefetch + hybrid GPU/CPU search) end to end on one
# Experiment 1 benchmark, vanilla vLLM 0.11.0 in the `telerag` env. It uses the same
# questions, index, embedder, nprobe (b_high) and top-k (K + K') as Slipstream's
# Experiment 1 full-context setting, and Slipstream's answer prompt.
#
# SYSTEM=telerag     prefetch + GPU search of the prefetched clusters, with faiss on
#                    the CPU for the missed ones (CPU_SEARCH=torch restores TeleRAG's
#                    original per-cluster torch matmul)
# SYSTEM=hyde_faiss  TeleRAG's baseline: no prefetch, faiss on the CPU for everything
# SYSTEM=teleslip    TeleRAG + Slipstream plug-in (vllm_e2e/eval_telerag_slipstream.py):
#                    the answer starts when the GPU search ends; the CPU search of the
#                    missed clusters finishes during decoding and is injected. Runs on
#                    Slipstream's vLLM (rag env) with the Experiment 1 `ours` settings.
# SYSTEM=teleslip_noinj  control: same start, CPU results dropped (no injection)
# SYSTEM=teleslip_wait   control: wait for the CPU search, start with the final top-K
#
# GPU buffer and prefetch budget. The paper (Sec. 4.1, 5.2) sets the buffer per
# hardware (24 GB on H200, 12 GB on H100, 3.75 GB on an RTX4090 with an 8B model) and
# the budget as B_link x t_LLM, calibrated once per hardware, pipeline and model.
#
# BOUND=<percent> (overrides SETTING) is a transmission bound: each question moves at
# most that share of the datastore (wiki 20.65 GiB, mtrag 1.40 GiB) to the GPU, and the
# buffer holds exactly that much (cache off). Paper reference points, NQ HyDE:
#   H100/H200, Llama-3-8B   moves 16.6% of its index, hit rate 93.2%  (ours: 22.5% gives 93.2%)
#   RTX4090, Llama-3.2-3B   moves 11.6%,              hit rate 87.3%  (ours: 15.0% gives 87.3%)
# (our hit rates measured as calculate_hit_rate.py does, on the 500 llama-8b NQ HyDE
# passages). Named settings (SETTING=):
#   hit93    = BOUND 22.5 on wiki: our NQ hit rate matches the paper's 93.2%
#   hit87    = BOUND 15.0 on wiki: matches the paper's 87.3% (no 8B number for RTX4090)
#   h200     buffer 24 GB, budget 10 GB: the paper's numbers as they are
#   rtx4090  buffer 3.75 GB, budget 7 GB (capped by the buffer): the paper's numbers
#   formula  buffer 24 GB, budget B_link x t_LLM on our hardware: 55.6 GB/s pinned H2D x
#            HyDE time (llama-8b 0.45 s -> 25 GB, qwen-32b 1.30 s -> 72 GB), more than the
#            20.6 GiB wiki index, so the whole index moves to the GPU
# The paper's GB values are absolute; our wiki index is 20.6 GiB against its 61 GB, so the
# same GB cover a larger share of it (10 GB gives a 98.7% NQ hit rate here).
# Only memory is emulated for the RTX4090 settings; compute and PCIe stay the H200's.
# CACHE=0 (default) clears the buffer before each question, as the paper's single-GPU
# runs do; CACHE=1 keeps TeleRAG's cross-question cache (half the buffer).
# To fit a 24 GB buffer next to the LLM on one GPU, vLLM gets gpu_memory_utilization
# 0.78 instead of 0.85; for one request at a time the KV cache stays far larger than
# needed. All TeleRAG and baseline runs use 0.78.
#
# Usage: GPU=0 BENCH=nq_open|triviaqa|hotpot_stream|asqa|mtrag [SYSTEM=telerag|hyde_faiss]
#        [SETTING=hit93|hit87|h200|rtx4090|formula | BOUND=<percent>] [CACHE=0|1]
#        [LLM=qwen-32b|llama-8b]
#        [RUN=1|2|3] [N=500] [PORT0=29101] [CPU_SEARCH=faiss|torch] [MEM=0.78] [OUT=...]
#        bash vllm_e2e/run_e2e.sh
#        (SYSTEM=telerag|hyde_faiss|teleslip|teleslip_noinj|teleslip_wait)
set -euo pipefail
# A relative OUT is relative to the caller, not to this repo.
if [ -n "${OUT:-}" ] && [ "${OUT#/}" = "$OUT" ]; then OUT="$PWD/$OUT"; fi
cd "$(dirname "$0")/.."

ENV=${TELERAG_ENV:-/path/to/envs/telerag}            # vanilla vLLM 0.11.0 env
export PATH=$ENV/bin:$PATH          # RAGAcc starts services with `python3 -m ragacc.*`
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}
export VLLM_USE_V1=1

GPU=${GPU:?set GPU}
BENCH=${BENCH:?set BENCH}
SYSTEM=${SYSTEM:-telerag}
LLM=${LLM:-qwen-32b}
RUN=${RUN:-1}
N=${N:-500}
PORT0=${PORT0:-29101}
CPU_SEARCH=${CPU_SEARCH:-faiss}
SETTING=${SETTING:-hit93}
BOUND=${BOUND:-}
CACHE=${CACHE:-0}
MEM=${MEM:-0.78}
RAG=${SLIPSTREAM_ROOT:-/path/to/slipstream-release}   # holds data/ (corpora, task files) and results/
DATA=${TELERAG_DATA:-/path/to/TeleRAG_data}           # TeleRAG-format indexes (convert_faiss_index.py)
BGE=$(ls -d ${HF_HOME:-$HOME/.cache/huggingface}/hub/models--BAAI--bge-large-en-v1.5/snapshots/*/ | head -1)

case "$LLM" in
  qwen-32b) LLM_PATH=/path/to/hf_cache/hub/models--Qwen--Qwen2.5-32B-Instruct; FORMULA_GB=72 ;;
  llama-8b) LLM_PATH=/path/to/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; FORMULA_GB=25 ;;
  *) echo "unknown LLM $LLM"; exit 1 ;;
esac
case "$BENCH" in   # Experiment 1 benchmarks.yaml: nprobe_high, K + K', max_model_len
  nq_open)       DS=faiss_wiki;  NPROBE=64;  TOPK=3; MAXLEN=4096 ;;
  triviaqa)      DS=faiss_wiki;  NPROBE=256; TOPK=7; MAXLEN=4096 ;;
  hotpot_stream) DS=faiss_wiki;  NPROBE=64;  TOPK=4; MAXLEN=4096 ;;
  asqa)          DS=faiss_wiki;  NPROBE=64;  TOPK=5; MAXLEN=4096 ;;
  mtrag)         DS=faiss_mtrag; NPROBE=256; TOPK=7; MAXLEN=8192 ;;
  *) echo "unknown BENCH $BENCH"; exit 1 ;;
esac
if [ -n "$BOUND" ]; then   # transmission bound: BOUND% of this datastore, in GiB
  BUDGET=$(python3 -c "import json; print(round($BOUND / 100 * json.load(open('$DATA/$DS/IVF1024,Flat.meta.json'))['total_gb'], 3))")
  VM=$BUDGET; SETTING=bound$BOUND
else
  case "$SETTING" in
    hit93)   VM=4.65; BUDGET=4.65 ;;
    hit87)   VM=3.10; BUDGET=3.10 ;;
    h200)    VM=24;   BUDGET=10 ;;
    rtx4090) VM=3.75; BUDGET=7 ;;
    formula) VM=24;   BUDGET=$FORMULA_GB ;;
    *) echo "unknown SETTING $SETTING"; exit 1 ;;
  esac
fi
CSUF=""; [ "$CACHE" = 1 ] && CSUF="_cache"
PYBIN=python3; DRIVER=vllm_e2e/eval_telerag_e2e.py; SYS_ENV=""; MODE=inject
case "$SYSTEM" in
  telerag)    INDEX=ragacc; NAME=telerag_$SETTING$CSUF ;;
  hyde_faiss) INDEX=faiss;  NAME=hyde_faiss ;;     # no prefetch, so SETTING does not apply
  teleslip|teleslip_noinj|teleslip_wait)
              INDEX=ragacc; NAME=${SYSTEM}_$SETTING; CSUF=""; CACHE=0
              case "$SYSTEM" in teleslip_noinj) MODE=none ;; teleslip_wait) MODE=wait ;; esac
              [ "$CPU_SEARCH" = faiss ] || { echo "teleslip needs CPU_SEARCH=faiss"; exit 1; }
              PYBIN=${SLIPSTREAM_PY:-/path/to/envs/rag/bin/python}   # Slipstream's env (modified vLLM)
              DRIVER=vllm_e2e/eval_telerag_slipstream.py
              # Experiment 1 methods.yaml `ours`, plus its PAD reserve (benchmarks.yaml max_d_prime)
              SYS_ENV="SKIPPAD_INJECTION_AWARE_APC=1 SKIPPAD_SHADOW_ATTEND_D=1 SKIPPAD_KV_ANNEAL_START=0.9
                       SKIPPAD_KV_ANNEAL_STEPS=20 SKIPPAD_INCREMENTAL_INJECT=1 SKIPPAD_STREAMING_INJECT=1
                       SKIPPAD_STREAMING_INJECT_NO_STABLE=1 SKIPPAD_STREAMING_INJECT_GRADUAL_KP=1
                       SKIPPAD_MAX_D_PRIME=64" ;;
  *) echo "unknown SYSTEM $SYSTEM"; exit 1 ;;
esac
SUF=""; [ "$RUN" != 1 ] && SUF="_run$RUN"     # same run folders as Experiment 1
OUT=${OUT:-$RAG/results/telerag_e2e_$LLM$SUF/${BENCH}__${NAME}.jsonl}

for p in $PORT0 $((PORT0 + 1)) $((PORT0 + 2)); do
  if ss -ltn | grep -q ":$p "; then echo "port $p in use"; exit 1; fi
done

# The driver plays TeleRAG's RAG service, so it gets the same NUMA binding
# (both GPUs sit on NUMA node 0 here).
CUDA_VISIBLE_DEVICES=$GPU env $SYS_ENV numactl -m 0 -N 0 -- "$PYBIN" "$DRIVER" \
  --bench "$BENCH" --tasks "$RAG/data/telerag_tasks/$BENCH.jsonl" \
  --doc-ids "$RAG/data/$DS/doc_ids.txt" --texts "$RAG/data/$DS/texts.jsonl" \
  --output "$OUT" --num-questions "$N" \
  --llm-model "$LLM_PATH" --llm-dtype float16 --llm-gpu-mem-util "$MEM" \
  --llm-max-model-len "$MAXLEN" --llm-enable-apc 1 --cross-query-cache "$CACHE" \
  --inject-mode "$MODE" \
  --emb-model "$BGE" --embed-dim 1024 \
  --index-type "$INDEX" --cpu-search "$CPU_SEARCH" \
  --index-load-dir "$DATA/$DS" --index-key "IVF1024,Flat" \
  --nprobe "$NPROBE" --topk "$TOPK" --vm-size "$VM" --prefetch-budget "$BUDGET" \
  --retrieval-port "$PORT0" --llm-port $((PORT0 + 1)) --nccl-port $((PORT0 + 2)) \
  --retrieval-gpu-id "$GPU" --llm-gpu-id "$GPU" --numa-node 0
