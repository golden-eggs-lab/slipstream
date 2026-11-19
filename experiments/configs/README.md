# configs — meta / orchestration for the matrix experiments

This is the **orchestration layer**, not a pile of per-experiment parameters: a *declarative
experiment matrix* + registries that `../runners/run_exp.py` composes into the full run. It covers
the two **matrix** experiments (Exp1 main, Exp2 cross-index). Everything else is bespoke — see
"Where does an experiment's config live?" at the bottom.

### The matrix spec — pass one to `run_exp.py`
`run_exp` reads a spec, takes the cartesian product of its axes (**benchmarks × methods × LLMs ×
cold/warm**), and generates the per-cell CLI invocation of each benchmark's driver.

| Spec | Experiment |
|---|---|
| `main.yaml` | Exp1 main comparison — all benchmarks × 5 LLMs |
| `cross_index.yaml` | Exp2 cross-index — HNSW / Annoy / LSH (IVF reuses `main`) |

(mean ± std over 3 runs = run a spec 3× with a distinct `results_dir`; that suffix was the *only*
per-run difference, so the copies aren't duplicated here.)

### The registries — referenced by the spec (by filename)
| File | one declarative card per… |
|---|---|
| `benchmarks.yaml` · `benchmarks_xindex.yaml` | **benchmark**: its `eval_script`, data paths, budgets `(K, K', nprobe)`, metric, and optional `env` (e.g. TopiOCQA's `SKIPPAD_CONV_RETRIEVAL`) |
| `methods.yaml` | **method**: `method_arg` + its `SKIPPAD_*` env overrides — `baseline` (Small-context) / `static_seq` (Full-context) / `ours` (Slipstream) / `piperag` / `piperag_slip` (PipeRAG+Slipstream, Experiment 6), plus `wo_attn` + `wo_stream` ablations |
| `llms.yaml` | **LLM**: model path (the 5 decoders, incl. Mistral-Large-2 at tp=2) |
| `calibration_max_d_prime.json` | per-benchmark PAD-block (`MAX_D_PRIME`) calibration |

### Where does an experiment's config live?
- **Matrix experiments** (Exp1 main, Exp2 cross-index) → **here**, in this meta layer.
- **Bespoke experiments** (precision · replay · piperag · telerag · overhead · sensitivity ·
  load-balance · rope-shift · db-scaling) → **inside
  the experiment's own script** (hardcoded params / `argparse` defaults / `sweep.sh`), because they
  are single-purpose scripts, not matrix sweeps — not in this directory.

> A spec's `exp_id` names the results output directory the study scripts read from — a data-dir
> identifier, not a filename, so it is left unchanged.
