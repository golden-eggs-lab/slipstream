#!/usr/bin/env bash
# Launch one replay-harness arm (eval_order_ablation.py) with the `ours` method env, copied
# verbatim from experiments/configs/methods.yaml, so the replay is the same method as the logged
# Experiment 1 run and only the arm (order / timing / records kept) varies.
#   bash experiments/studies/replay/run_replay.sh <bench> <arm> [gpu] [max_examples] [extra args]
#   e.g. run_replay.sh nq_open sorted 0
#        run_replay.sh asqa orig 1 0 --delay-tokens 64 --output results/order_ablation/asqa__delay64__qwen-32b.jsonl
#        run_replay.sh mtrag clean 0 0 --gold oneshot
# Run from the repository root; PY (default: python) selects the interpreter.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source env.sh

PY=${PY:-python}
BENCH=${1:?bench}
ARM=${2:?arm}
GPU=${3:-0}
N=${4:-0}

export SKIPPAD_INJECTION_AWARE_APC=1
export SKIPPAD_SHADOW_ATTEND_D=1
export SKIPPAD_KV_ANNEAL_START=0.9
export SKIPPAD_KV_ANNEAL_STEPS=20
export SKIPPAD_INCREMENTAL_INJECT=1
export SKIPPAD_STREAMING_INJECT=1
export SKIPPAD_STREAMING_INJECT_NO_STABLE=1
export SKIPPAD_STREAMING_INJECT_GRADUAL_KP=1
export CUDA_VISIBLE_DEVICES=$GPU

exec $PY experiments/studies/replay/eval_order_ablation.py --bench "$BENCH" --arm "$ARM" \
     --gpu "$GPU" --max-examples "$N" "${@:5}"
