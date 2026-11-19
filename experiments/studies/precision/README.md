# precision — Experiment 3 (recall and precision of the streamed records)

`compute_recall_precision_curves.py` reads the logged Slipstream runs (Experiment 1 on IVF, the
cross-index sweep of Experiment 2 for HNSW / Annoy / LSH; NQ-open, ASQA, MTRAG; qwen-32b) and
computes, after the initial set D and after every injected batch, the recall and precision of the
records delivered so far, cumulatively and per batch. It imports the record loaders of
`../replay/eval_order_ablation.py`.

```bash
python experiments/studies/precision/compute_recall_precision_curves.py --gold oneshot   # the paper's figure
python experiments/studies/precision/compute_recall_precision_curves.py                  # against gold records
```
`--gold oneshot` scores against Full-context's final result (the one-shot search with the full
budget); the default scores against each benchmark's gold records.
