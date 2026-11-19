# studies — dedicated code per paper experiment

Each subdir holds one experiment's own scripts. Experiments whose only "code" is the shared
drivers + a config (main comparison, sensitivity, ablation) carry a README instead of a `.py`.
Experiment numbers follow the paper.

| Subdir | Paper experiment | Contents |
|---|---|---|
| `cross-index/` | 2 — Across index families | `aggregate_xindex.py`, `recall_by_index.py` |
| `precision/` | 3 — Recall and precision of the streamed records | `compute_recall_precision_curves.py` |
| `replay/` | 4 — Effect of precision · 5 — Cardinality · 12 — Delivery order · 13 — Injection timing | deterministic replay harness `eval_order_ablation.py` + `run_replay.sh`, and the table scripts |
| `piperag/` | 6 — Multi-round QA (TopiOCQA rows) · 7 — Periodic retrieval, generation-as-query | `run_topiocqa_table8.sh`; `analyze_matrix.py` — drivers live in `../benchmarks/` |
| `telerag/` | 8 — Comparison with TeleRAG · 9 — Slipstream as a TeleRAG plug-in | patch + overlay for upstream TeleRAG, `compare_telerag.py`, `analyze_teleslip.py` |
| `ablation/` | 10 — w/o integ · 11 — Periodic injection | README → `methods.yaml` `wo_attn` / `wo_stream` (no dedicated py) |
| `overhead/` | 14 — Streaming-retrieval overhead | `streaming_overhead.py` — streaming == one-shot, all index families |
| `sensitivity/` | 16 — Sensitivity study | `sweep.sh` + README (no dedicated py) |
| `load-balance/` | 17 — CPU–GPU utilization | `run_util_sweep.sh` + `util_summary.py` (`slipstream/util_sampler.py`) |
| `db-scaling/` | 18 — Scaling with datastore size | `build_downsampled_corpus.py` |
| `rope-shift/` | Injection justification (RoPE-shift table) | `rope_shift.py` — standalone HF, reserved-padding vs naive splice |

The **main comparison** (Experiment 1, all benchmarks × 5 LLMs) has no subdir here — it is just the
`../benchmarks/` drivers run via `../runners/run_exp.py` with `../configs/main.yaml`. The MTRAG
rows of Experiment 6 are `../benchmarks/eval_mtrag_stream.py` with methods `ours` / `piperag` /
`piperag_slip` and prefix caching off (`SKIPPAD_INJECTION_AWARE_APC=0`), as in `run_topiocqa_table8.sh`.

**Config for these bespoke studies is *embedded in each script*** (hardcoded params / `argparse`
defaults / `sweep.sh`) — they are single-purpose, not matrix sweeps, so nothing here reads
`../configs/` (that meta layer only drives Experiment 1 and the Experiment 2 cross-index sweep).
