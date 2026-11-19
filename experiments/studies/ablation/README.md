# ablation — component ablations (paper Experiments 5 & 6)

**No dedicated Python script.** Each ablation is realized as a *method variant* in
`../../configs/methods.yaml`, run over the same shared drivers as everything else
(`runners/run_exp.py` with the ablation methods, qwen-32b):

| Method (in `methods.yaml`) | Paper | What it turns off |
|---|---|---|
| `wo_attn` | **Experiment 10** — ablating **mid-decode context integration** (labeled `w/o integ.`) | the integration itself: D′-attend-D + KV anneal + Q re-prefill all OFF. Periodic injection stays on, so streamed records are merely *present* in the cache, not *integrated* into the ongoing decode. |
| `wo_stream` | **Experiment 11** — ablating **periodic injection** (labeled `without periodic injection`) | the periodic emission: one fresh blocking search at `nprobe_high`, injected ONCE at the end instead of in mid-flight batches. Mid-decode context integration stays on. |

**Experiment 11 (the chunk-cure figure)** compares the full method (`ours`, periodic injection)
against `wo_stream` (single deferred injection), with queries **stratified by D′ lateness** — the
fraction of the answer already generated when that single deferred injection lands. Each x-axis
bin is a different lateness stratum; within a bin the two bars are the same queries, one run with
periodic injection and one without. It is derived from the result JSONL (`ours` vs `wo_stream` per
stratum), not from a separate driver.

The mid-decode-integration *sub*-decomposition (leave-one-out of D′-attend-D / Q-reprefill / anneal)
is **not in the paper** and has been removed.
