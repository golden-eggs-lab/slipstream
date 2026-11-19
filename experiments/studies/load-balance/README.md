# load-balance — Experiment 17 (CPU–GPU utilization)

The search-budget increment Δb (`SKIPPAD_SI_CHUNK_SIZE` = 1 / 2 / 4 / 8) is swept with hardware
utilization sampled over each request's generation window, from the start of prefill to the last
answer token (`SKIPPAD_UTIL_SAMPLE=1`, `slipstream/util_sampler.py`). qwen-32b, IVF, NQ-open and
ASQA (200 questions) and MTRAG (150 turns), 3 runs.

- **CPU utilization**: on-CPU time of the single-threaded streaming search divided by the window's
  duration, i.e. the share of one core it keeps busy.
- **GPU utilization**: NVML hardware utilization, averaged over the window's samples (about one
  every 200 ms).
- **Ratio**: CPU utilization / GPU utilization, from the per-run means.

```bash
bash   experiments/studies/load-balance/run_util_sweep.sh     # results/util_sweep{,_run2,_run3}/
python experiments/studies/load-balance/util_summary.py       # mean ± std over the 3 runs
```
