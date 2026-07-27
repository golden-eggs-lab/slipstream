# analysis — result post-processing tools (benchmark-agnostic)

Two tools that run over the per-query result `.jsonl` any driver writes:

- **`report.py`** — reads per-method result JSONs (+ optional quality-eval JSONs) and prints a
  unified comparison table with all metrics. The quick "how did the methods compare" view.
- **`eval_quality.py`** — offline quality judge beyond EM/F1: **BERTScore** (semantic),
  **LLM correctness** (binary judge), and **RAGAS** FactualCorrectness / AnswerCorrectness.
  Produces the quality JSONs that `report.py` can fold in.

Both read result files by path — nothing benchmark-specific — so they live here rather than under
any one experiment.
