# sensitivity — retrieval-knob sensitivity (paper §Robustness)

**No dedicated Python script.** The study sweeps three retrieval knobs, one at a time, over the
shared eval driver (`../../benchmarks/eval_asqa.py`, representative Standard-RAG benchmark),
holding the other two at the benchmark default:

| Knob | Sweep points | How it's passed |
|---|---|---|
| retrieval budget `nprobe` (low–high) | 1-16 · 1-64 · **4-64** · 4-256 · 16-256 | `--nprobe-low / --nprobe-high` |
| documents `(K, K')` | 1-1 · 2-2 · **3-2** · 3-4 · 5-4 | `--top-k / --top-k-dp` |
| batch size (docs / injected chunk) | **1** · 2 · 4 · 8 | env `SKIPPAD_SI_CHUNK_SIZE` |

`sweep.sh` lists these and invokes the driver for each point; aggregate the resulting per-query
`.jsonl` to get the sensitivity numbers (reported in the paper §Robustness, normalized to
Full-context).
