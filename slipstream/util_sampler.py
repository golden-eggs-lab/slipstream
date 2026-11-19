"""Hardware utilization over Slipstream's generation window (Experiment 17, CPU-GPU utilization).

Enabled with SKIPPAD_UTIL_SAMPLE=1: eval_common.run_masked_pad_streaming_inject then
adds these fields to each request's timings, recorded with the sp_ prefix:
  util_window_ms   window = generation start (prefill) .. last answer token
  util_gpu         mean NVML GPU utilization (% of time a kernel ran) over the
                   hardware samples inside the window
  util_gpu_n       number of those samples
  util_cpu_cores   cores the streaming search used: worker threads that ran in the window
  util_cpu         CPU utilization of those cores: their CPU time in the window /
                   (window x util_cpu_cores)
  util_cpu_ms      that CPU time
CPU time is the kernel's per-thread on-CPU time (/proc/self/task/<tid>/schedstat,
ns), sampled every 5 ms for the threads asyncio.to_thread runs the streaming search
on (named asyncio_*). The IVF streaming search calls faiss search_preassigned for one
query, which runs on a single thread. GPU samples come from nvmlDeviceGetSamples for
the GPU in CUDA_VISIBLE_DEVICES (NVML numbers GPUs physically).

The paper reports, per request, CPU utilization = util_cpu_ms / util_window_ms (the share of one
core the single-threaded search keeps busy), GPU utilization = util_gpu, and their ratio
(see experiments/studies/load-balance/).
"""
import bisect
import os
import threading
import time

import pynvml

PERIOD_S = 0.005


class UtilSampler:
    def __init__(self):
        pynvml.nvmlInit()
        gpu = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu)
        self.epoch_minus_perf = time.time() - time.perf_counter()
        self.lock = threading.Lock()
        self.t = []      # perf_counter of each CPU sample
        self.cpu = []    # {tid: on-CPU ns} at that time
        threading.Thread(target=self._loop, daemon=True, name="util-sampler").start()

    def _loop(self):
        while True:
            snap = {}
            for th in threading.enumerate():
                if th.name.startswith("asyncio_") and th.native_id:
                    try:
                        with open(f"/proc/self/task/{th.native_id}/schedstat") as f:
                            snap[th.native_id] = int(f.read().split()[0])
                    except OSError:
                        pass
            with self.lock:
                self.t.append(time.perf_counter())
                self.cpu.append(snap)
                if len(self.t) > 400_000:          # keep about the last half hour
                    del self.t[:200_000], self.cpu[:200_000]
            time.sleep(PERIOD_S)

    def window(self, t0, t1):
        """Utilization between perf_counter times t0 and t1."""
        out = {"util_window_ms": (t1 - t0) * 1000.0}
        with self.lock:
            i0 = max(0, bisect.bisect_right(self.t, t0) - 1)
            i1 = max(0, bisect.bisect_right(self.t, t1) - 1)
            before, after = self.cpu[i0], self.cpu[i1]
        busy = {tid: ns - before.get(tid, 0) for tid, ns in after.items()}
        busy = {tid: ns for tid, ns in busy.items() if ns > 1_000_000}   # ran > 1 ms
        cores = len(busy)
        cpu_ns = sum(busy.values())
        out["util_cpu_cores"] = cores
        out["util_cpu_ms"] = cpu_ns / 1e6
        out["util_cpu"] = 100.0 * cpu_ns / ((t1 - t0) * 1e9 * cores) if cores else 0.0
        try:
            since_us = int((t0 + self.epoch_minus_perf) * 1e6)
            end_us = int((t1 + self.epoch_minus_perf) * 1e6)
            _, samples = pynvml.nvmlDeviceGetSamples(
                self.handle, pynvml.NVML_GPU_UTILIZATION_SAMPLES, since_us)
            vals = [s.sampleValue.uiVal for s in samples if since_us <= s.timeStamp <= end_us]
        except pynvml.NVMLError:
            vals = []
        out["util_gpu_n"] = len(vals)
        out["util_gpu"] = sum(vals) / len(vals) if vals else None
        return out


_SAMPLER = None


def get_sampler():
    """The process-wide sampler, started on first use; None unless SKIPPAD_UTIL_SAMPLE=1."""
    global _SAMPLER
    if _SAMPLER is None and os.environ.get("SKIPPAD_UTIL_SAMPLE") == "1":
        _SAMPLER = UtilSampler()
    return _SAMPLER
