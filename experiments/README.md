# experiments/ — reproduce the paper

Run everything after `source ../env.sh` (puts `slipstream/` + `experiments/benchmarks/` on
`PYTHONPATH`). Structure: the shared machinery (drivers / index build / runner / configs / analysis)
is factored out; the rest is organized by paper experiment under `studies/`.

```
experiments/
├── benchmarks/     # all eval drivers — one shared, interconnected import web (see note)
├── index_build/    # build the ANN indexes / corpora the drivers read
├── runner/ (runners/) # config-driven launcher + aggregation
├── analysis/       # benchmark-agnostic result tools (report, quality judge)
├── configs/        # per-benchmark retrieval budgets K/K', run definitions (YAML = ground truth)
└── studies/        # dedicated code per paper experiment (see studies/README)
```

### benchmarks/ — the eval drivers (produce per-query JSONL)
One driver per benchmark; each runs the three methods (Small-context / Full-context / Slipstream):
`eval_nq` `eval_triviaqa` `eval_asqa` `eval_hotpot_stream` (HotpotQA; `--bench bamboogle` for Bamboogle)
`eval_mtrag_stream` `eval_topiocqa` (Standard RAG; the last two multi-round) ·
`eval_agent` (ReAct) · `eval_graphrag` + `kg2rag_build_kg` + `kg2rag_retrieval` (GraphRAG/KG2RAG) ·
`eval_piperag_genq` + `eval_piperag_hotpot` (gen-as-query).
They form an import web (`eval_agent → eval_piperag_hotpot → eval_piperag_genq`,
`eval_graphrag → kg2rag_retrieval`) so they stay in one directory; other experiments **reuse** them
via different configs. **Output = per-query `.jsonl`** (one row per question).

### runner/ + configs/ — how the drivers are driven
`runners/run_exp.py` is the YAML-driven launcher (reads each benchmark's `eval_script` +
budgets from `configs/`, checkpoint-resume safe); `runners/aggregate_csv.py` turns the per-query
`.jsonl` into the **summary CSV** (paper-table shape). Also `calibrate_max_d_prime.py` (PAD-block
calibration) and `alce_citation_eval.py` (ASQA citation P/R).

**Where does config live?** The **meta** experiment-matrix (benchmarks × methods × LLMs) lives in
`configs/` and drives the two matrix experiments (Exp1 main, Exp2 cross-index) via `run_exp`. Every
**other** experiment's specific params are embedded in its own study script (hardcoded / `argparse`
/ `sweep.sh`) — see `configs/README` and each `studies/*` script.

### The two output tiers
- **eval drivers → long per-query `.jsonl`** (raw, one row per question)
- **aggregators + some studies → summary `.csv`/`.json`** (≈ a paper table); the paper reports
  these numbers (result files are not shipped — this is a code release).

### studies/ — per-experiment code
`cross-index` · `precision` · `replay` · `piperag` · `telerag` · `ablation` · `overhead` · `sensitivity` ·
`load-balance` · `db-scaling` · `rope-shift`.
See `studies/README.md`. (Main comparison / sensitivity / ablation have no dedicated `.py` — they
are the shared drivers + a config/method; their READMEs say which.)

> Raw per-query results, corpora, and prebuilt indexes are **not** in this release (multi-TB);
> paths in the drivers are absolute to the original environment and must be adjusted.
