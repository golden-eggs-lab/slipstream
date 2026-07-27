#!/usr/bin/env python
"""Paper experiments runner — YAML-driven, checkpoint-resume safe.

Reads exp.yaml + sub-configs, loops over (bench × method × llm × mode) cells,
and invokes the underlying eval_*.py with the right env vars + CLI args.

Resume contract:
  - Each cell writes to {results_dir}/{cell_id}.jsonl (one example per line).
  - On launch, runner checks if cell file has N_target lines:
      * Yes → skip cell (already done).
      * No  → launch eval with --resume + --output-jsonl pointing at file;
              the eval script appends from current line count.
  - If eval crashes mid-run, runner sees the partial jsonl and re-launches.
    eval script picks up from idx = line_count.

Cell ID:  {bench}__{method}__{llm}__{mode}

Usage:
  python run_exp.py configs/main.yaml
  python run_exp.py exp.yaml --dry-run            # show plan, don't run
  python run_exp.py exp.yaml --benches asqa mtrag # subset
  python run_exp.py exp.yaml --llms llama-8b      # subset
  python run_exp.py exp.yaml --max-restarts 5     # cap restarts/cell
"""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    print("ERROR: PyYAML required. pip install pyyaml", file=sys.stderr)
    sys.exit(1)


REPO_ROOT = Path(__file__).resolve().parent.parent.parent  # paper_experiments/runners → repo


def load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_exp_config(exp_yaml_path: Path) -> dict:
    exp = load_yaml(exp_yaml_path)
    base = exp_yaml_path.parent
    exp["benchmarks_data"] = load_yaml(base / exp["benchmarks_yaml"])
    exp["methods_data"]    = load_yaml(base / exp["methods_yaml"])
    exp["llms_data"]       = load_yaml(base / exp["llms_yaml"])
    return exp


def select_subset(data_dict: dict, requested: list[str], axis_name: str) -> dict:
    if not requested:
        return data_dict
    missing = [k for k in requested if k not in data_dict]
    if missing:
        raise KeyError(f"{axis_name} not found in config: {missing}")
    return {k: data_dict[k] for k in requested}


def cell_id(bench: str, method: str, llm: str, mode: str) -> str:
    return f"{bench}__{method}__{llm}__{mode}"


def cell_output_path(exp: dict, cid: str) -> Path:
    return REPO_ROOT / exp["results_dir"] / f"{cid}.jsonl"


def cell_log_path(exp: dict, cid: str) -> Path:
    return REPO_ROOT / exp["logs_dir"] / f"{cid}.log"


def count_jsonl_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path) as f:
        return sum(1 for _ in f)


def drop_pagecache(bench_cfg: dict) -> None:
    """Drop OS pagecache for retrieval files associated with the benchmark.

    Uses posix_fadvise(POSIX_FADV_DONTNEED) — no sudo required, drops
    pagecache for ONLY the specific files (index, doc_ids, texts). System-wide
    `echo 3 > drop_caches` requires sudo with cached password and is not
    portable; per-file fadvise is sufficient for our retrieval-bound cold
    measurement (FAISS index mmap pages are the dominant cache).

    Falls back to silent no-op if a file is missing.
    """
    candidates = []
    for key in ("index", "doc_ids", "texts"):
        path = bench_cfg.get(key)
        if not path:
            continue
        path_abs = REPO_ROOT / path
        if path_abs.exists() and path_abs.is_file():
            candidates.append(path_abs)
    # Also drop CompactDS index if bench is gpqa/mmlupro (no explicit index in yaml)
    compactds = (REPO_ROOT / "data/compactds/embeddings/index_IVFPQ"
                 / "index_IVFPQ.100000000.768.65536.64.faiss")
    if not candidates and compactds.exists():
        candidates.append(compactds)

    dropped = []
    for p in candidates:
        try:
            with open(p, "rb") as f:
                size = os.fstat(f.fileno()).st_size
                os.posix_fadvise(f.fileno(), 0, size, os.POSIX_FADV_DONTNEED)
            dropped.append((p.name, size))
        except OSError:
            pass
    if dropped:
        total_gb = sum(s for _, s in dropped) / 1e9
        names = ", ".join(n for n, _ in dropped)
        print(f"  [cold] dropped pagecache for {len(dropped)} files "
              f"({total_gb:.1f}GB): {names}", flush=True)
    else:
        print(f"  [cold] no retrieval files to drop (will still skip vLLM "
              f"engine reuse via fresh process)", flush=True)


def build_env(exp: dict, method_cfg: dict, llm_cfg: dict, gpu_str: str) -> dict:
    env = os.environ.copy()
    env.update({str(k): str(v) for k, v in method_cfg.get("env", {}).items()})
    # Respect outer-set CUDA_VISIBLE_DEVICES (lets multi-GPU systems run
    # several run_exp.py processes in parallel on different GPUs).
    # Only override if not externally set.
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        env["CUDA_VISIBLE_DEVICES"] = gpu_str
    return env


def build_cli(bench_cfg: dict, method_cfg: dict, llm_cfg: dict, hp: dict,
              n_examples: int, output_path: Path, resume_from_idx: int) -> list[str]:
    """Build the eval script CLI invocation."""
    eval_script = REPO_ROOT / bench_cfg["eval_script"]
    py = "/path/to/miniconda3/envs/rag/bin/python"
    cmd = [
        py, str(eval_script),
        "--method", method_cfg["method_arg"],
        "--top-k", str(hp["top_k"]),
        "--top-k-dp", str(hp["top_k_dp"]),
        "--nprobe-low", str(hp["nprobe_low"]),
        "--nprobe-high", str(hp["nprobe_high"]),
        "--max-examples", str(n_examples),
        "--model", llm_cfg["model_path"],
        "--output", str(output_path),
        "--tp", str(llm_cfg.get("tp", 1)),
    ]
    # max_d_prime — currently hard-coded in eval scripts; will add CLI in next step.
    # For now record in env so eval scripts can pick up.
    # (TODO: thread --max-d-prime as a CLI arg in step 4)

    if hp.get("max_d_prime"):
        # As temporary mechanism, pass via env. Eval scripts will be updated
        # to read SKIPPAD_MAX_D_PRIME or take --max-d-prime CLI flag.
        # See "Plumb MAX_D_PRIME" todo.
        pass

    if "index" in bench_cfg:
        cmd += ["--index", str(REPO_ROOT / bench_cfg["index"])]
    if "doc_ids" in bench_cfg:
        cmd += ["--doc-ids", str(REPO_ROOT / bench_cfg["doc_ids"])]
    if "texts" in bench_cfg:
        cmd += ["--texts", str(REPO_ROOT / bench_cfg["texts"])]

    if bench_cfg.get("extra_args"):
        cmd += bench_cfg["extra_args"].split()

    # Resume is auto-detected by eval scripts via ResumableJSONL (counts
    # existing lines in --output file). Don't pass --resume-from-idx as a
    # CLI arg — none of the eval scripts accept it; they'd argparse-error.
    _ = resume_from_idx  # kept in signature for documentation purposes

    return cmd


def run_one_cell(exp: dict, bench: str, method: str, llm: str, mode: str,
                 mode_cfg: dict, max_restarts: int = 5,
                 dry_run: bool = False, n_examples_override: int = None) -> dict:
    """Run a single cell with checkpoint-resume + crash retry.
    Returns {status: ok|partial|failed, n_done: int, n_target: int, restarts: int}.
    """
    bench_cfg  = exp["benchmarks_data"][bench]
    method_cfg = exp["methods_data"][method]
    llm_cfg    = exp["llms_data"][llm]
    hp         = bench_cfg["hyperparams"]
    n_target   = n_examples_override or bench_cfg["n_examples"]

    cid = cell_id(bench, method, llm, mode)
    out_path = cell_output_path(exp, cid)
    log_path = cell_log_path(exp, cid)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Cell: {cid} ===", flush=True)
    print(f"  bench={bench} method={method} llm={llm} mode={mode}", flush=True)
    print(f"  out={out_path}", flush=True)

    # Explicit skip list (env RUN_EXP_SKIP_CELLS="bench:method,bench:method").
    # Default empty → skips nothing. Used to bypass known-hanging combos (e.g.
    # mtrag:wo_stream — the multi-turn WO_STREAMING single-inject path deadlocks).
    _skip = {s.strip() for s in os.environ.get("RUN_EXP_SKIP_CELLS", "").split(",") if s.strip()}
    if f"{bench}:{method}" in _skip:
        print(f"  ⊘ SKIP (in RUN_EXP_SKIP_CELLS): {bench}:{method}", flush=True)
        return {"status": "skipped", "n_done": count_jsonl_lines(out_path),
                "n_target": n_target, "restarts": 0}

    # Resume check
    n_done = count_jsonl_lines(out_path)
    if exp.get("resume", True) and n_done >= n_target:
        print(f"  ✓ already complete ({n_done}/{n_target}), skipping", flush=True)
        return {"status": "ok", "n_done": n_done, "n_target": n_target,
                "restarts": 0}
    if n_done > 0:
        print(f"  ↻ partial ({n_done}/{n_target}), resuming from idx={n_done}",
              flush=True)

    # Cold mode pre: drop pagecache for this bench's retrieval files
    if mode_cfg.get("drop_pagecache"):
        drop_pagecache(bench_cfg)

    # GPU selection: TP=1 → single GPU; TP=2 → both
    gpu_str = "0" if llm_cfg.get("tp", 1) == 1 else "0,1"

    env = build_env(exp, method_cfg, llm_cfg, gpu_str)
    # Pass max_d_prime as env var (eval scripts read SKIPPAD_MAX_D_PRIME if set)
    if hp.get("max_d_prime"):
        env["SKIPPAD_MAX_D_PRIME"] = str(hp["max_d_prime"])

    restarts = 0
    while restarts <= max_restarts:
        n_done = count_jsonl_lines(out_path)
        if n_done >= n_target:
            break
        cmd = build_cli(bench_cfg, method_cfg, llm_cfg, hp,
                        n_target, out_path, n_done)
        print(f"  [run {restarts}] cmd: {' '.join(str(x) for x in cmd)}",
              flush=True)
        if dry_run:
            return {"status": "dry", "n_done": n_done, "n_target": n_target,
                    "restarts": restarts}

        with open(log_path, "a") as log_f:
            log_f.write(f"\n=== run {restarts} at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
            log_f.flush()
            # Per-cell wall-clock cap. Default 3h (unchanged); override via
            # RUN_EXP_CELL_TIMEOUT (seconds) to fail-fast on hangs (e.g. the
            # multi-turn WO_STREAMING path) instead of freezing the whole queue.
            _cell_to = int(os.environ.get("RUN_EXP_CELL_TIMEOUT", 3 * 3600))
            try:
                proc = subprocess.run(cmd, env=env, stdout=log_f, stderr=log_f,
                                      timeout=_cell_to)
            except subprocess.TimeoutExpired:
                print(f"  [run {restarts}] TIMEOUT after {_cell_to}s", flush=True)
                restarts += 1
                continue
        n_now = count_jsonl_lines(out_path)
        if proc.returncode == 0 and n_now >= n_target:
            print(f"  ✓ run {restarts} completed (n={n_now}/{n_target})",
                  flush=True)
            break
        elif n_now > n_done:
            print(f"  ↻ run {restarts} progressed n={n_done}→{n_now} but "
                  f"didn't reach {n_target} (rc={proc.returncode}); restarting",
                  flush=True)
            restarts += 1
        else:
            print(f"  ✗ run {restarts} no progress (n={n_now}, rc={proc.returncode}); "
                  "restarting (likely re-init issue)", flush=True)
            restarts += 1

    final_n = count_jsonl_lines(out_path)
    if final_n >= n_target:
        return {"status": "ok", "n_done": final_n, "n_target": n_target,
                "restarts": restarts}
    return {"status": "partial" if final_n > 0 else "failed",
            "n_done": final_n, "n_target": n_target, "restarts": restarts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_yaml", type=Path)
    ap.add_argument("--benches", nargs="*", default=None)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--llms",    nargs="*", default=None)
    ap.add_argument("--modes",   nargs="*", default=None,
                    help="cold/warm subset")
    ap.add_argument("--max-restarts", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--n-examples", type=int, default=None,
                    help="Override per-bench n_examples (for smoke sweeps)")
    args = ap.parse_args()

    exp = resolve_exp_config(args.exp_yaml)

    # Apply subset filters
    benches = select_subset(exp["benchmarks_data"],
                            args.benches or exp.get("benchmarks") or [],
                            "benchmark")
    methods = select_subset(exp["methods_data"],
                            args.methods or exp.get("methods") or [],
                            "method")
    llms    = select_subset(exp["llms_data"],
                            args.llms or exp.get("llms") or [],
                            "llm")

    # Mode filter
    all_modes = exp.get("runs_per_cell", [{"mode": "warm"}])
    if args.modes:
        all_modes = [m for m in all_modes if m["mode"] in args.modes]

    plan = []
    for bench in benches:
        for method in methods:
            for llm in llms:
                for mode_cfg in all_modes:
                    plan.append((bench, method, llm, mode_cfg["mode"], mode_cfg))

    print(f"Plan: {len(plan)} cells "
          f"({len(benches)} benches × {len(methods)} methods × "
          f"{len(llms)} llms × {len(all_modes)} modes)",
          flush=True)

    results = []
    for bench, method, llm, mode, mode_cfg in plan:
        r = run_one_cell(exp, bench, method, llm, mode, mode_cfg,
                         max_restarts=args.max_restarts, dry_run=args.dry_run,
                         n_examples_override=args.n_examples)
        r.update({"bench": bench, "method": method, "llm": llm, "mode": mode})
        results.append(r)

    # Print summary
    print("\n=== Summary ===", flush=True)
    ok = sum(1 for r in results if r["status"] == "ok")
    partial = sum(1 for r in results if r["status"] == "partial")
    failed = sum(1 for r in results if r["status"] == "failed")
    dry = sum(1 for r in results if r["status"] == "dry")
    print(f"  ok={ok}  partial={partial}  failed={failed}  dry={dry}  total={len(results)}",
          flush=True)
    for r in results:
        if r["status"] in ("partial", "failed"):
            print(f"  ! {r['bench']}/{r['method']}/{r['llm']}/{r['mode']}: "
                  f"{r['n_done']}/{r['n_target']} restarts={r['restarts']}",
                  flush=True)


if __name__ == "__main__":
    main()
