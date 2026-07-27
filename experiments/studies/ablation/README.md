# ablation — component ablation (paper §Ablation)

**No dedicated Python script.** The ablation is realized as *method variants* in
`../../configs/methods.yaml`, run over the same shared drivers as everything else
(`runners/run_exp.py` with the ablation methods, qwen-32b):

| Method (in `methods.yaml`) | What it turns off | Paper result |
|---|---|---|
| `wo_attn` | attention management (D′-attend-D + KV anneal + Q re-prefill all OFF); streaming stays on | **wo_attn** ablation |
| `wo_stream` | streaming & chunked injection (one fresh blocking search at `nprobe_high`, injected once); attention mgmt stays on | drives the **chunk-cure** finding |

The **chunk-cure** figure compares the full method (`ours`) vs `wo_stream` on the main runs — i.e.
it is derived from the Experiment-1 result JSONL (`ours` vs `wo_stream` at each natural inject
offset), not from a separate driver. The attention-management *sub*-decomposition (leave-one-out
of D′-attend-D / Q-reprefill / anneal) is **not in the paper** and has been removed.
