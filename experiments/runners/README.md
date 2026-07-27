# runners — drive the matrix experiments + turn results into tables

The config-driven launcher and post-run aggregation for the two `configs/`-driven experiments
(Exp1 main, Exp2 cross-index). The bespoke studies under `studies/` do not use these.

| Script | Role |
|---|---|
| `run_exp.py` | **the launcher** — reads a spec (`../configs/main.yaml` / `cross_index.yaml`), takes the cartesian product benchmarks × methods × LLMs × cold/warm, and invokes each benchmark's `eval_script` with the right env + CLI args. Checkpoint-resume safe. |
| `aggregate_csv.py` | turns the per-query result `.jsonl` into a paper-ready **summary CSV** |
| `calibrate_max_d_prime.py` | estimates `MAX_D_PRIME` (PAD blocks reserved for D′ KV) per benchmark → `../configs/calibration_max_d_prime.json` |
| `alce_citation_eval.py` | ASQA **citation** precision/recall (ALCE), post-hoc over existing ASQA `.jsonl` |

> Usage examples are in each script's header. Data/index paths are absolute to the original
> environment and must be adjusted.
