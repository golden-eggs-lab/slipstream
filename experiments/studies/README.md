# studies — dedicated code per paper experiment

Each subdir holds one experiment's own scripts. Experiments whose only "code" is the shared
drivers + a config (main comparison, sensitivity, ablation) carry a README instead of a `.py`.

| Subdir | Paper section / figure | Contents |
|---|---|---|
| `cross-index/` | §Internal — index-family variation (Fig. exp2-bars) | `aggregate_xindex.py`, `recall_by_index.py` |
| `piperag/` | Exp 4 — periodic-retrieval, generation-as-query | `analyze_matrix.py` — drivers live in `../benchmarks/eval_piperag_*` |
| `overhead/` | §Overhead | `streaming_overhead.py` — streaming == one-shot, all index families |
| `db-scaling/` | §Robustness — DB-size scaling | `build_downsampled_corpus.py` |
| `rope-shift/` | §Injection justification (RoPE-shift table) | `rope_shift.py` — standalone HF, reserved-padding vs naive splice |
| `sensitivity/` | §Robustness — knob sensitivity | `sweep.sh` + README (no dedicated py) |
| `ablation/` | Exp 5 (w/o integ) + Exp 6 (periodic injection) | README → `methods.yaml` `wo_attn` / `wo_stream` (no dedicated py) |

The **main comparison** (Exp1, all benchmarks × 4 LLM) has no subdir here — it is just the
`../benchmarks/` drivers run via `../runners/run_exp.py` with `../configs/main.yaml`.

**Config for these bespoke studies is *embedded in each script*** (hardcoded params / `argparse`
defaults / `sweep.sh`) — they are single-purpose, not matrix sweeps, so nothing here reads
`../configs/` (that meta layer only drives Exp1 main + Exp2 cross-index).
