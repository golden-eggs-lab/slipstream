#!/usr/bin/env bash
# Source this from anywhere to run Slipstream code:  source env.sh
#
# Code uses BARE top-level imports (e.g. `from eval_common import ...`,
# `from hnsw_streaming import build_hnsw_views`). The core library lives in
# slipstream/ and the shared benchmark drivers in experiments/benchmarks/; both
# must be on PYTHONPATH so drivers and study scripts can resolve them. Each script
# also adds its own directory to sys.path, so intra-directory imports just work.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export PYTHONPATH="$REPO/slipstream:$REPO/experiments/benchmarks:${PYTHONPATH:-}"
echo "Slipstream PYTHONPATH -> $REPO/{slipstream, experiments/benchmarks}"
