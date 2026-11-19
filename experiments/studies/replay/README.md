# replay — deterministic replay harness (Experiments 4, 5, 12, 13)

`eval_order_ablation.py` replays logged Slipstream runs (Experiment 1 on IVF; the cross-index
sweep of Experiment 2 for HNSW / Annoy / LSH) with the retrieved records, batch sizes and injection
points held fixed, and changes one thing per arm. Injections are gated on a fixed generated-token
count instead of wall-clock time, so every arm is deterministic and paired differences reflect only
question sampling. qwen-32b.

| Paper experiment | Arms (`run_replay.sh <bench> <arm> …`) | Table script |
|---|---|---|
| 4 — Effect of precision on answer quality | `orig` vs. `clean --gold oneshot` (drop injected records outside Full-context's final result) | `build_noise_ablation_latex.py --gold oneshot` |
| 5 — Cardinality of the streamed records | counts: none (Experiment 1 logs); controls: `cap` (matched cardinality, at most K′ injected), `static_same` (matched evidence: Slipstream's records prefilled) | `build_inject_count_latex.py`, `build_budget_latex.py` |
| 12 — Delivery order (H1) | `orig` / `sorted` (oracle: one-shot full-budget rank) / `random --seed 0,1,2` | `build_order_ablation_latex.py` |
| 13 — Injection timing (H2) | `orig --delay-tokens 8 / 16 / 32 / 64 / 128 / 256` | `build_timing_ablation_latex.py` (numbers: `analyze_timing_ablation.py`) |

Order: `order_ablation_scores.py --bench <bench>` first (one-shot full-budget scores, used by
`sorted`), then the arms, then the table scripts. `analyze_order_ablation_ext.py` holds the shared
loaders and metrics (the Experiment 1 metric of each benchmark).

```bash
python experiments/studies/replay/order_ablation_scores.py --bench nq_open
bash   experiments/studies/replay/run_replay.sh nq_open orig 0
bash   experiments/studies/replay/run_replay.sh nq_open sorted 0
bash   experiments/studies/replay/run_replay.sh nq_open orig 0 0 --delay-tokens 64 \
       --output results/order_ablation/nq_open__delay64__qwen-32b.jsonl
python experiments/studies/replay/build_order_ablation_latex.py
```
