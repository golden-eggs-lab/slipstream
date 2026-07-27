#!/usr/bin/env bash
# Sensitivity study (paper §Robustness) — retrieval-knob sensitivity.
# There is no dedicated driver: the study varies ONE retrieval knob at a time from the
# benchmark default, holding the other two fixed, on the SHARED eval driver, then aggregates
# the per-query JSONL the driver writes. The three knobs + their sweep points (the paper's) are
# listed below; the aggregated result ships as results/exp6_data.json.
#
# Run from the repo root after `source env.sh`. NOTE: data/index paths inside the driver are
# absolute to the original environment — adjust them (or symlink a data root) before running.
set -euo pipefail
DRIVER=experiments/benchmarks/eval_asqa.py       # representative Standard-RAG bench (also eval_nq.py / eval_mtrag_stream.py)
FIXED="--method skippad --llm qwen-32b -n 500"   # Slipstream, held fixed across the sweep

# (1) retrieval budget — nprobe (low high)              default: 4 64
for np in "1 16" "1 64" "4 64" "4 256" "16 256"; do set -- $np
  python "$DRIVER" $FIXED --nprobe-low "$1" --nprobe-high "$2" --top-k 3 --top-k-dp 2
done

# (2) documents — (K K') = #docs in prompt / #injected  default: 3 2
for kk in "1 1" "2 2" "3 2" "3 4" "5 4"; do set -- $kk
  python "$DRIVER" $FIXED --top-k "$1" --top-k-dp "$2" --nprobe-low 4 --nprobe-high 64
done

# (3) batch size — docs per injected chunk (env)        default: 1
for cs in 1 2 4 8; do
  SKIPPAD_SI_CHUNK_SIZE="$cs" python "$DRIVER" $FIXED --top-k 3 --top-k-dp 2 --nprobe-low 4 --nprobe-high 64
done
