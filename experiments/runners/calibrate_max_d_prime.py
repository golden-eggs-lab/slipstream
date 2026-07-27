#!/usr/bin/env python
"""Estimate MAX_D_PRIME (PAD blocks reserved for D' KV) per benchmark.

For each benchmark, sample N docs from its retrieval corpus, measure token
length distribution (using the model's tokenizer), and compute the PAD-block
budget needed to safely hold (K + K') docs at p95 token length.

Formula:
  pad_tokens = ceil((K + K') × p95(doc_tokens) × safety_factor / BLOCK_SIZE)
                                                                × BLOCK_SIZE
  MAX_D_PRIME = pad_tokens / BLOCK_SIZE  (blocks)

Output: YAML snippet to paste into benchmarks.yaml hyperparams sections.

Usage:
  python calibrate_max_d_prime.py configs/main.yaml
  python calibrate_max_d_prime.py exp.yaml --sample-n 100 --safety 1.5
"""
from __future__ import annotations
import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

BLOCK_SIZE = 16  # vLLM page block size (constant)


def load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def sample_doc_texts_from_jsonl(texts_path: Path, n: int,
                                 seed: int = 42) -> list[str]:
    """Reservoir-sample n docs' text fields from a JSONL corpus."""
    rng = random.Random(seed)
    sampled: list[str] = []
    with open(texts_path) as f:
        for i, line in enumerate(f):
            try:
                obj = json.loads(line)
            except Exception:
                continue
            text = obj.get("text") or obj.get("contents") or ""
            if not text:
                continue
            if len(sampled) < n:
                sampled.append(text)
            else:
                # Reservoir: keep with probability n/(i+1)
                j = rng.randint(0, i)
                if j < n:
                    sampled[j] = text
    return sampled


def compute_pad_blocks(doc_tokens_p95: float, top_k: int, top_k_dp: int,
                        safety: float = 1.5) -> tuple[int, int]:
    """Return (pad_tokens, pad_blocks) needed for (K+K') docs at p95 token length."""
    raw_tokens = (top_k + top_k_dp) * doc_tokens_p95 * safety
    pad_blocks = math.ceil(raw_tokens / BLOCK_SIZE)
    pad_tokens = pad_blocks * BLOCK_SIZE
    return pad_tokens, pad_blocks


def calibrate_one(bench_name: str, bench_cfg: dict, tokenizer,
                   sample_n: int, safety: float) -> dict:
    texts_path = bench_cfg.get("texts")
    if not texts_path:
        return {"skipped": True, "reason": "no texts path in config"}
    texts_path_abs = REPO_ROOT / texts_path
    if not texts_path_abs.exists():
        return {"skipped": True, "reason": f"texts file not found: {texts_path_abs}"}

    print(f"\n=== {bench_name} ===", flush=True)
    print(f"  Sampling {sample_n} docs from {texts_path_abs}...", flush=True)
    texts = sample_doc_texts_from_jsonl(texts_path_abs, sample_n)
    if not texts:
        return {"skipped": True, "reason": "no docs sampled"}
    print(f"  Got {len(texts)} doc texts; tokenizing...", flush=True)

    lengths = [len(tokenizer.encode(t, add_special_tokens=False)) for t in texts]
    lengths_np = np.array(lengths)
    stats = {
        "n_sampled":  len(lengths),
        "min":        int(lengths_np.min()),
        "p50":        int(np.percentile(lengths_np, 50)),
        "p90":        int(np.percentile(lengths_np, 90)),
        "p95":        int(np.percentile(lengths_np, 95)),
        "p99":        int(np.percentile(lengths_np, 99)),
        "max":        int(lengths_np.max()),
        "mean":       float(lengths_np.mean()),
    }

    hp = bench_cfg.get("hyperparams", {})
    top_k = hp.get("top_k", 3)
    top_k_dp = hp.get("top_k_dp", 2)
    p95 = stats["p95"]
    pad_tokens, pad_blocks = compute_pad_blocks(p95, top_k, top_k_dp, safety)

    current_mdp = hp.get("max_d_prime", 64)
    rec = "✓ current sufficient" if pad_blocks <= current_mdp else "⚠ needs bump"
    print(f"  Doc tokens p50/p95/p99: {stats['p50']}/{stats['p95']}/{stats['p99']}",
          flush=True)
    print(f"  K={top_k} K'={top_k_dp} safety={safety} → "
          f"need {pad_blocks} blocks ({pad_tokens} tok)  "
          f"[current={current_mdp}]  {rec}", flush=True)

    return {
        "stats":             stats,
        "top_k":             top_k,
        "top_k_dp":          top_k_dp,
        "safety_factor":     safety,
        "recommended_blocks": pad_blocks,
        "recommended_tokens": pad_tokens,
        "current_blocks":     current_mdp,
        "sufficient":         pad_blocks <= current_mdp,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_yaml", type=Path)
    ap.add_argument("--sample-n", type=int, default=100,
                    help="docs to sample per bench")
    ap.add_argument("--safety", type=float, default=1.5,
                    help="safety multiplier on top of p95 (buffer for long-tail)")
    ap.add_argument("--tokenizer", default=None,
                    help="HF model path for tokenizer (default: Llama-3.1-8B)")
    ap.add_argument("--benches", nargs="*", default=None)
    args = ap.parse_args()

    exp = load_yaml(args.exp_yaml)
    base = args.exp_yaml.parent
    benchmarks = load_yaml(base / exp["benchmarks_yaml"])

    if args.benches:
        benchmarks = {k: v for k, v in benchmarks.items() if k in args.benches}

    # Tokenizer — default to Llama-3.1-8B (canonical for our setup)
    from transformers import AutoTokenizer
    tok_path = args.tokenizer or (
        "/path/to/hf_cache/hub/"
        "models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/"
        "0e9e39f249a16976918f6564b8830bc894c89659")
    print(f"Loading tokenizer: {tok_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(tok_path)

    summary = {}
    for bench, cfg in benchmarks.items():
        summary[bench] = calibrate_one(bench, cfg, tokenizer,
                                       args.sample_n, args.safety)

    # Emit YAML patch for benchmarks.yaml
    print("\n\n=== YAML patch for benchmarks.yaml ===\n")
    for bench, r in summary.items():
        if r.get("skipped"):
            continue
        rec = r["recommended_blocks"]
        old = r["current_blocks"]
        if rec != old:
            print(f"# {bench}: bump max_d_prime {old} → {rec}")
            print(f"{bench}:")
            print(f"  hyperparams:")
            print(f"    max_d_prime: {rec}")
            print()

    # JSON dump for downstream
    out_json = args.exp_yaml.parent / "calibration_max_d_prime.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDetailed stats saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
