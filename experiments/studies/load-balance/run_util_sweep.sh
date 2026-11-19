#!/bin/bash
# Experiment 17 (CPU-GPU utilization): the search-budget increment (Δb = SKIPPAD_SI_CHUNK_SIZE)
# swept over 1 / 2 / 4 / 8 with hardware utilization sampled over each request's generation window
# (SKIPPAD_UTIL_SAMPLE=1, slipstream/util_sampler.py). qwen-32b, Slipstream (`ours` env from
# experiments/configs/methods.yaml), IVF, NQ-open and ASQA (200 questions) and MTRAG (150 turns),
# each benchmark's Experiment 1 configuration otherwise, 5 warm-up questions, 3 runs
#   -> results/util_sweep{,_run2,_run3}/<bench>/chunk_<Δb>.jsonl ; summarize with util_summary.py.
# One lane per GPU (Δb 1 and 4 on GPU0, 2 and 8 on GPU1). Complete cells are skipped.
# Run from anywhere; MODEL (default below) and PY (default: python) can be overridden.
set -uo pipefail
cd "$(dirname "$0")/../../.."
source env.sh
PY=${PY:-python}
MODEL=${MODEL:-/path/to/hf_cache/hub/models--Qwen--Qwen2.5-32B-Instruct}
OURS_ENV="SKIPPAD_INJECTION_AWARE_APC=1 SKIPPAD_SHADOW_ATTEND_D=1 SKIPPAD_KV_ANNEAL_START=0.9
SKIPPAD_KV_ANNEAL_STEPS=20 SKIPPAD_INCREMENTAL_INJECT=1 SKIPPAD_STREAMING_INJECT=1
SKIPPAD_STREAMING_INJECT_NO_STABLE=1 SKIPPAD_STREAMING_INJECT_GRADUAL_KP=1"
mkdir -p logs/util_sweep
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

job(){ # $1 = GPU, $2 = run, $3 = bench, $4 = Δb
  local G=$1 R=$2 B=$3 C=$4 suf="" EVAL EXTRA K KDP NPH MDP MEX
  [ "$R" != 1 ] && suf="_run$R"
  case "$B" in
    nq)    EVAL=experiments/benchmarks/eval_nq.py;   K=1; KDP=2; NPH=64;  MDP=64;  MEX=200
           EXTRA="--index data/faiss_wiki/index.ivf --doc-ids data/faiss_wiki/doc_ids.txt --texts data/faiss_wiki/texts.jsonl" ;;
    asqa)  EVAL=experiments/benchmarks/eval_asqa.py; K=3; KDP=2; NPH=64;  MDP=64;  MEX=200
           EXTRA="--index data/faiss_wiki/index.ivf --doc-ids data/faiss_wiki/doc_ids.txt --texts data/faiss_wiki/texts.jsonl" ;;
    mtrag) EVAL=experiments/benchmarks/eval_mtrag_stream.py; K=3; KDP=4; NPH=256; MDP=224; MEX=150
           EXTRA="--multi-turn --max-model-len 8192" ;;
  esac
  local OUT="results/util_sweep$suf/$B/chunk_$C.jsonl" LOG="logs/util_sweep/run${R}_${B}_chunk$C.log"
  mkdir -p "$(dirname "$OUT")"
  if [ "$(grep -c . "$OUT" 2>/dev/null || echo 0)" -ge "$MEX" ]; then log "[skip] $OUT"; return 0; fi
  log "GPU $G: run $R $B Δb=$C"
  env CUDA_VISIBLE_DEVICES=$G $OURS_ENV SKIPPAD_MAX_D_PRIME=$MDP SKIPPAD_SI_CHUNK_SIZE=$C SKIPPAD_UTIL_SAMPLE=1 \
    $PY $EVAL --method skippad --model "$MODEL" --top-k $K --top-k-dp $KDP --nprobe-low 4 --nprobe-high $NPH \
    --max-examples $MEX --warmup 5 --tp 1 --output "$OUT" $EXTRA > "$LOG" 2>&1 \
    && log "GPU $G: run $R $B Δb=$C done" || { log "[FAIL] run $R $B Δb=$C (see $LOG)"; return 1; }
}
lane(){ # $1 = GPU, then run:bench:Δb items
  local G=$1; shift
  for it in "$@"; do IFS=: read -r R B C <<< "$it"; job "$G" "$R" "$B" "$C" || return 1; done
}

L0=(); L1=()
for R in 1 2 3; do
  for B in nq asqa mtrag; do
    L0+=("$R:$B:1" "$R:$B:4"); L1+=("$R:$B:2" "$R:$B:8")
  done
done
log "=== utilization sweep START ==="
lane 0 "${L0[@]}" & A=$!
lane 1 "${L1[@]}" & B=$!
wait $A; RA=$?; wait $B; RB=$?
log "=== utilization sweep DONE (GPU0 rc=$RA, GPU1 rc=$RB) ==="
[ "$RA" = 0 ] && [ "$RB" = 0 ]
