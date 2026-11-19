#!/bin/bash
# Experiment 6 (multi-round QA vs. PipeRAG), TopiOCQA rows of Table 8: Slipstream / PipeRAG /
# PipeRAG+Slipstream (methods ours / piperag / piperag_slip of experiments/configs/methods.yaml),
# qwen-32b, 3 runs, prefix caching off (SKIPPAD_INJECTION_AWARE_APC=0) for a fair TTFT comparison,
# 5 warm-up turns. TopiOCQA dev split, the first 1000 turns, in NQ-open's configuration
# (K=1, K'=2, nprobe 4/64, max_d_prime 64) with history-aware retrieval for every method
# (SKIPPAD_CONV_RETRIEVAL=1), as in the Experiment 1 TopiOCQA cells.
#   -> results/table8_topiocqa/run{1,2,3}/{ours,piperag,piperag_slip}.jsonl
# The quality columns: EM is in the result rows; the LLM-judge column comes from
#   python experiments/analysis/eval_quality.py results/table8_topiocqa/judge_input/*.json \
#     --metrics llm_correct --judge-url http://localhost:8100/v1 --output-dir results/table8_topiocqa/judge_out
# with Qwen2.5-72B-Instruct served on that URL (e.g. `vllm serve Qwen/Qwen2.5-72B-Instruct
# --tensor-parallel-size 2 --port 8100`), the same judge as the MTRAG rows. This script writes the
# judge inputs (warm-up rows dropped) once all nine runs are complete.
# Lanes: GPU1 runs run1 then run2; GPU0 runs run3 (method order reversed). PipeRAG and
# PipeRAG+Slipstream carry cross-turn state, so a partial output is restarted from scratch.
set -uo pipefail
cd "$(dirname "$0")/../../.."
source env.sh
PY=${PY:-python}
MODEL=${MODEL:-/path/to/hf_cache/hub/models--Qwen--Qwen2.5-32B-Instruct}
OUT=results/table8_topiocqa
N=1000
OURS="SKIPPAD_SHADOW_ATTEND_D=1 SKIPPAD_KV_ANNEAL_START=0.9 SKIPPAD_KV_ANNEAL_STEPS=20 SKIPPAD_INCREMENTAL_INJECT=1
SKIPPAD_STREAMING_INJECT=1 SKIPPAD_STREAMING_INJECT_NO_STABLE=1 SKIPPAD_STREAMING_INJECT_GRADUAL_KP=1"
PIPE_SLIP="$OURS SKIPPAD_MULTIROUND_STALE_INJECT=1 SKIPPAD_STALE_PREFILL=1"
COMMON="SKIPPAD_INJECTION_AWARE_APC=0 SKIPPAD_MAX_D_PRIME=64 SKIPPAD_CONV_RETRIEVAL=1"
mkdir -p logs
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

run(){ # run_dir tag method_arg extra_env gpu
  local RD=$1 T=$2 MA=$3 EX=$4 G=$5
  local out="$OUT/$RD/$T.jsonl" lf="logs/table8_topiocqa_${RD}_${T}.log"
  mkdir -p "$OUT/$RD"
  if [ -s "$out" ]; then
    if [ "$(grep -c . "$out")" -ge "$N" ]; then log "SKIP $RD/$T (complete)"; return; fi
    mv "$out" "$out.partial.$(date +%s)"; log "moved partial $RD/$T aside, restarting"
  fi
  log "$RD/$T (method=$MA, gpu=$G)"
  CUDA_VISIBLE_DEVICES=$G env $COMMON $EX $PY experiments/benchmarks/eval_topiocqa.py \
    --method "$MA" --multi-turn --top-k 1 --top-k-dp 2 --nprobe-low 4 --nprobe-high 64 \
    --model "$MODEL" --max-model-len 8192 --warmup 5 --max-examples $N --output "$out" \
    > "$lf" 2>&1 && log "$RD/$T done" || log "[FAIL] $RD/$T (see $lf)"
}

log "=== Table 8 TopiOCQA START ==="
( for RD in run1 run2; do
    run $RD ours         skippad "$OURS"      1
    run $RD piperag      piperag ""           1
    run $RD piperag_slip skippad "$PIPE_SLIP" 1
  done ) & L1=$!
( run run3 piperag_slip skippad "$PIPE_SLIP" 0
  run run3 piperag      piperag ""           0
  run run3 ours         skippad "$OURS"      0 ) & L0=$!
wait $L1 $L0

# judge inputs: one JSON list per run and method, warm-up rows dropped
mkdir -p "$OUT/judge_input"
$PY - "$OUT" <<'EOF'
import json, os, sys
base = sys.argv[1]
for rd in ("run1", "run2", "run3"):
    for m in ("ours", "piperag", "piperag_slip"):
        src = f"{base}/{rd}/{m}.jsonl"
        if not os.path.exists(src):
            print("missing", src); continue
        rows = [r for r in map(json.loads, filter(str.strip, open(src))) if not r.get("is_warmup")]
        json.dump(rows, open(f"{base}/judge_input/{rd}_{m}.json", "w"), ensure_ascii=False)
        print(rd, m, len(rows))
EOF
log "=== Table 8 TopiOCQA DONE (judge inputs in $OUT/judge_input) ==="
