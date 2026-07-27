#!/usr/bin/env python
"""Aggregate per-cell JSONL results into a paper-ready CSV.

For each {bench, method, llm, mode} cell, compute:
  - Quality: primary_metric + secondary_metrics (mean over valid examples)
  - Efficiency: mean/p50/p95 of UserTTFT_ms + E2E_ms (UserTTFT+decode)
  - Stats: n_valid, n_skipped, n_error, n_warmup

Output CSV columns:
  bench, method, llm, mode, n_total, n_valid,
  <primary_metric>,
  <secondary_metric_1>, <secondary_metric_2>, ...,
  user_ttft_mean_ms, user_ttft_p95_ms,
  e2e_mean_ms, e2e_p95_ms,
  decode_mean_ms, decode_p95_ms,
  n_warmup, n_error, n_skipped

Usage:
  python aggregate_csv.py configs/main.yaml
  python aggregate_csv.py exp.yaml --output exp1.csv
"""
from __future__ import annotations
import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path
from statistics import mean, median

import yaml


# ── Tot_qid (luck-neutral MC accuracy) ──────────────────────────────────────
# `correct` field in JSONL = Tot_fix: extracted_answer with random.seed(42)
# global stream for fallback → run-order-dependent. Tot_qid uses per-qid seed
# for fallback so config-independent. See post_seedfix_anchors.md +
# scripts/eval_gpqa.py:765-799.

_MC_BENCH_CFG = {
    "gpqa":     {"n_options": 4,  "fallback_seed_prefix": "gpqa-fallback"},
    "mmlu_pro": {"n_options": 10, "fallback_seed_prefix": "mmlu_pro"},
}


def _extract_mc_letter(text: str, n_options: int) -> str | None:
    if not text:
        return None
    last = "ABCDEFGHIJ"[n_options - 1]
    pat = f"[A-{last}]"
    for rgx in (
        rf"[Tt]he correct answer is:?\s*\(?({pat})\)?",
        rf"[Tt]he answer is:?\s*\(?({pat})\)?",
        rf"answer is:?\s*\(?({pat})\)?",
    ):
        m = re.search(rgx, text, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    ms = re.findall(rf"\b({pat})\b", text)
    return ms[-1].upper() if ms else None


def compute_tot_qid(bench: str, valid: list[dict]) -> tuple[float, float, float]:
    """Returns (tot_qid, fb_rate, nonfb_acc) or (None, None, None) if N/A."""
    cfg = _MC_BENCH_CFG.get(bench)
    if not cfg or not valid:
        return None, None, None
    n_opts = cfg["n_options"]
    seed_prefix = cfg["fallback_seed_prefix"]
    chs = "ABCDEFGHIJ"[:n_opts]
    n = qid_correct = fb_n = nonfb_correct = 0
    for r in valid:
        n += 1
        gold = (r.get("gold_answer") or "").upper()
        letter = _extract_mc_letter(r.get("answer", ""), n_opts)
        if letter is None:
            fb_n += 1
            qid_key = r.get("question_id", r.get("id", r.get("idx")))
            per = random.Random(f"{seed_prefix}::{qid_key}").choice(chs)
            if per == gold:
                qid_correct += 1
        else:
            if letter == gold:
                nonfb_correct += 1
                qid_correct += 1
    nonfb_n = n - fb_n
    return (
        qid_correct / n,
        fb_n / n,
        nonfb_correct / nonfb_n if nonfb_n else float("nan"),
    )

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def percentile(values: list[float], p: float) -> float:
    """Inclusive percentile (p in [0, 100])."""
    if not values:
        return float("nan")
    vals = sorted(values)
    if len(vals) == 1:
        return vals[0]
    k = (len(vals) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    if f == c:
        return vals[f]
    return vals[f] + (vals[c] - vals[f]) * (k - f)


def safe_mean(xs: list[float]) -> float:
    xs = [x for x in xs if x is not None]
    return mean(xs) if xs else float("nan")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    results = []
    with open(path) as f:
        for line in f:
            if line.strip():
                try:
                    results.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return results


def extract_timings(record: dict) -> tuple[float, float, float]:
    """Extract (user_ttft_ms, decode_ms, e2e_ms) from a result record.

    Each eval script prefixes timing keys with method-specific tag:
      baseline:    base_user_ttft_ms, base_decode_ms, base_total_gen_ms
      static_seq:  static_user_ttft_ms, ...
      skippad:     sp_user_ttft_ms, sp_decode_ms, ...
    Try each known prefix.
    """
    for prefix in ("sp_", "base_", "static_", ""):
        ut = record.get(f"{prefix}user_ttft_ms")
        dec = record.get(f"{prefix}decode_ms")
        if ut is not None:
            e2e = (ut + (dec or 0)) if dec is not None else None
            return ut, dec, e2e
    return None, None, None


def aggregate_cell(bench: str, method: str, llm: str, mode: str,
                   bench_cfg: dict, results_dir: Path) -> dict:
    cell_id = f"{bench}__{method}__{llm}__{mode}"
    jsonl_path = results_dir / f"{cell_id}.jsonl"
    # Also accept legacy .json
    json_path = results_dir / f"{cell_id}.json"

    if jsonl_path.exists():
        records = load_jsonl(jsonl_path)
    elif json_path.exists():
        try:
            with open(json_path) as f:
                records = json.load(f)
        except Exception:
            records = []
    else:
        records = []

    n_total = len(records)
    n_warmup = sum(1 for r in records if r.get("is_warmup"))
    n_error  = sum(1 for r in records if r.get("error"))
    n_skipped = sum(1 for r in records if r.get("skipped"))
    valid = [r for r in records
             if not r.get("error") and not r.get("skipped")
             and not r.get("is_warmup")]
    n_valid = len(valid)

    row = {
        "bench":     bench,
        "method":    method,
        "llm":       llm,
        "mode":      mode,
        "n_total":   n_total,
        "n_valid":   n_valid,
        "n_warmup":  n_warmup,
        "n_error":   n_error,
        "n_skipped": n_skipped,
    }

    if not valid:
        return row

    # Quality metrics — pull primary + secondaries from bench_cfg
    primary = bench_cfg.get("primary_metric")
    if primary:
        row[primary] = safe_mean([r.get(primary) for r in valid])
    for m in bench_cfg.get("secondary_metrics", []) or []:
        row[m] = safe_mean([r.get(m) for r in valid])

    # For MC reasoning benches (gpqa, mmlu_pro): also compute Tot_qid (luck-
    # neutral) — recompute extraction with per-qid seed for fallback.
    tot_qid, fb_rate, nonfb_acc = compute_tot_qid(bench, valid)
    if tot_qid is not None:
        row["tot_qid"]   = round(tot_qid, 4)
        row["fb_rate"]   = round(fb_rate, 4)
        row["nonfb_acc"] = round(nonfb_acc, 4) if nonfb_acc == nonfb_acc else None

    # Efficiency
    user_ttfts, decodes, e2es = [], [], []
    for r in valid:
        ut, dec, e2e = extract_timings(r)
        if ut is not None: user_ttfts.append(ut)
        if dec is not None: decodes.append(dec)
        if e2e is not None: e2es.append(e2e)

    if user_ttfts:
        row["user_ttft_mean_ms"] = round(safe_mean(user_ttfts), 2)
        row["user_ttft_p95_ms"]  = round(percentile(user_ttfts, 95), 2)
        row["user_ttft_min_ms"]  = round(min(user_ttfts), 2)
    if decodes:
        row["decode_mean_ms"] = round(safe_mean(decodes), 2)
        row["decode_p95_ms"]  = round(percentile(decodes, 95), 2)
    if e2es:
        row["e2e_mean_ms"] = round(safe_mean(e2es), 2)
        row["e2e_p95_ms"]  = round(percentile(e2es, 95), 2)
        row["e2e_min_ms"]  = round(min(e2es), 2)

    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_yaml", type=Path)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    exp_yaml = args.exp_yaml
    exp = load_yaml(exp_yaml)
    base = exp_yaml.parent
    benches  = load_yaml(base / exp["benchmarks_yaml"])
    methods  = load_yaml(base / exp["methods_yaml"])
    llms     = load_yaml(base / exp["llms_yaml"])

    results_dir = REPO_ROOT / exp["results_dir"]
    modes = [m["mode"] for m in exp.get("runs_per_cell", [{"mode": "warm"}])]

    rows = []
    for bench, bench_cfg in benches.items():
        for method in methods:
            for llm in llms:
                for mode in modes:
                    row = aggregate_cell(bench, method, llm, mode,
                                         bench_cfg, results_dir)
                    rows.append(row)

    # Collect all column keys
    all_cols = []
    seen = set()
    base_cols = ["bench", "method", "llm", "mode", "n_total", "n_valid"]
    for c in base_cols:
        all_cols.append(c); seen.add(c)
    # Quality columns first (after base)
    for bench_cfg in benches.values():
        keys = [bench_cfg.get("primary_metric")] + list(
            bench_cfg.get("secondary_metrics") or [])
        for k in keys:
            if k and k not in seen:
                all_cols.append(k); seen.add(k)
    # Tot_qid columns (for mmlu_pro / gpqa)
    for c in ("tot_qid", "fb_rate", "nonfb_acc"):
        if c not in seen:
            all_cols.append(c); seen.add(c)
    # Efficiency columns
    for c in ["user_ttft_mean_ms", "user_ttft_p95_ms", "user_ttft_min_ms",
              "e2e_mean_ms", "e2e_p95_ms", "e2e_min_ms",
              "decode_mean_ms", "decode_p95_ms"]:
        if c not in seen:
            all_cols.append(c); seen.add(c)
    # Stats columns at end
    for c in ["n_warmup", "n_error", "n_skipped"]:
        if c not in seen:
            all_cols.append(c); seen.add(c)

    out_path = args.output or (REPO_ROOT / exp["aggregate_csv"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"Wrote {len(rows)} cells × {len(all_cols)} cols → {out_path}",
          flush=True)
    # Brief summary to stdout
    n_with_data = sum(1 for r in rows if r["n_valid"] > 0)
    print(f"  {n_with_data}/{len(rows)} cells have valid data", flush=True)


if __name__ == "__main__":
    main()
