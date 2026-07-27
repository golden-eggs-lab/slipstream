"""
Unified report: read per-method result JSONs + optional quality eval JSONs,
output a complete comparison table with all metrics.

Usage:
    python scripts/report.py results/hotpot_fair/*.json
    python scripts/report.py results/hotpot_fair/*.json --quality-dir results/quality_eval/
    python scripts/report.py results/hotpot_fair/*.json --quality-dir results/quality_eval/ --output report.json
"""
import argparse, json, os, re, sys
from pathlib import Path
import numpy as np


# ── Method detection ──────────────────────────────────────────────────────────

# Map filename patterns → (method_key, display_name, prefix)
METHOD_PATTERNS = [
    (r"baseline",    "baseline",    "Baseline",    "base"),
    (r"l4",          "l4",          "Level 4",     "l4"),
    (r"skippad",     "skippad",     "SkipPAD",     "mp"),
    (r"static_seq",  "static_seq",  "Static seq",  "static_seq"),
    (r"static_ann",  "static_ann",  "Static ANN",  "static"),
    (r"static",      "static_ann",  "Static ANN",  "static"),  # fallback
]


def detect_method(filepath, data):
    """Detect method from filename. Returns (key, display, prefix)."""
    basename = Path(filepath).stem.lower()
    # Skip merged files
    if basename.startswith("merged"):
        return None
    for pattern, key, display, prefix in METHOD_PATTERNS:
        if re.search(rf"(^|[_/]){pattern}([_.]|$)", basename):
            return key, display, prefix
    # Fallback: detect from data keys
    sample = next((r for r in data if not r.get("skipped")), None)
    if sample:
        for pfx, key, display in [
            ("base_", "baseline", "Baseline"),
            ("l4_", "l4", "Level 4"),
            ("mp_", "skippad", "SkipPAD"),
            ("static_seq_", "static_seq", "Static seq"),
            ("static_", "static_ann", "Static ANN"),
        ]:
            if any(k.startswith(pfx) and k.endswith("_ttft_ms") for k in sample):
                return key, display, pfx.rstrip("_")
    return None


def mean(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(v)) if v else None


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ── Main ──────────────────────────────────────────────────────────────────────

def build_report(result_files, quality_dir=None):
    """Build report from result files + optional quality eval directory."""

    # Load each result file and detect method
    methods = {}  # key → {display, prefix, data, quality_data}
    for fpath in result_files:
        data = load_json(fpath)
        if not isinstance(data, list):
            continue
        info = detect_method(fpath, data)
        if info is None:
            print(f"  [skip] {fpath} (cannot detect method or merged file)")
            continue
        key, display, prefix = info
        methods[key] = {
            "display": display,
            "prefix": prefix,
            "data": data,
            "file": fpath,
            "quality_data": None,
        }

    if not methods:
        print("No valid result files found.")
        return None

    # Load quality eval data if available
    if quality_dir and os.path.isdir(quality_dir):
        for qfile in sorted(Path(quality_dir).glob("*.json")):
            if qfile.name == "comparison_report.json":
                continue
            qdata = load_json(str(qfile))
            if not isinstance(qdata, list):
                continue
            info = detect_method(str(qfile), qdata)
            if info is None:
                continue
            key = info[0]
            if key in methods:
                methods[key]["quality_data"] = qdata

    # Ordered display
    order = ["baseline", "l4", "skippad", "static_ann", "static_seq"]
    ordered_keys = [k for k in order if k in methods]
    # Add any methods not in the standard order
    for k in methods:
        if k not in ordered_keys:
            ordered_keys.append(k)

    # ── Compute metrics per method ────────────────────────────────────────
    def compute_metrics(data, prefix, quality_data=None, type_filter=None):
        """Compute all metrics for a method, optionally filtered by type."""
        rows = [r for r in data if not r.get("skipped")]
        if type_filter:
            rows = [r for r in rows if r.get("type") == type_filter]
        if not rows:
            return {}

        p = prefix  # e.g. "l4", "base", "mp", "static_seq", "static"

        m = {
            "n": len(rows),
            "em":        mean([r.get(f"{p}_em") for r in rows]),
            "rouge_l":   mean([r.get(f"{p}_rouge_l") for r in rows]),
            "token_f1":  mean([r.get(f"{p}_token_f1") for r in rows]),
            "recall_d":  mean([r.get("recall_d") for r in rows]),
            "recall_d_dp": mean([r.get("recall_d_dp") for r in rows]),
            "ttft_ms":   mean([r.get(f"{p}_ttft_ms") for r in rows]),
            "user_ttft_ms": mean([r.get(f"{p}_user_ttft_ms") for r in rows]),
            "decode_ms": mean([r.get(f"{p}_decode_ms") for r in rows]),
            "total_gen_ms": mean([r.get(f"{p}_total_gen_ms") for r in rows]),
            "tokens_per_sec": mean([r.get(f"{p}_tokens_per_sec") for r in rows]),
            "inject_offset_ms": mean([r.get(f"{p}_inject_offset_ms") for r in rows]),
            "frac_before_inject": mean([r.get(f"{p}_frac_decode_before_inject") for r in rows]),
        }

        # Retrieval timing
        if prefix in ("static", "static_seq"):
            m["retrieval_ms"] = mean([r.get(f"{p}_retrieval_ms") for r in rows])
        else:
            m["retrieval_ms"] = mean([r.get("d_retrieval_ms") for r in rows])

        # Quality eval metrics (from quality_dir files)
        if quality_data:
            qrows = [r for r in quality_data if not r.get("skipped")]
            if type_filter:
                qrows = [r for r in qrows if r.get("type") == type_filter]
            m["llm_correct"] = mean([r.get("q_llm_correct") for r in qrows])
            m["bertscore_f1"] = mean([r.get("q_bertscore_f1") for r in qrows])

        return m

    report = {}
    for type_label in ["all", "bridge", "comparison"]:
        tf = None if type_label == "all" else type_label
        report[type_label] = {}
        for key in ordered_keys:
            mi = methods[key]
            report[type_label][key] = compute_metrics(
                mi["data"], mi["prefix"], mi["quality_data"], tf)

    # ── Print table ───────────────────────────────────────────────────────
    W = 13
    displays = [methods[k]["display"] for k in ordered_keys]
    n_cols = len(displays)
    hdr = f"{'Metric':<32}" + "".join(f" {d:>{W}}" for d in displays)
    sep = "=" * (32 + n_cols * (W + 1))
    dash = "-" * (32 + n_cols * (W + 1))

    def fmt_val(v, fmt):
        if v is None:
            return f"{'—':>{W}}"
        return f"{v:>{W}{fmt}}"

    def print_row(label, metric, fmt=".3f", section="all"):
        vals = [report[section].get(k, {}).get(metric) for k in ordered_keys]
        line = f"{label:<32}" + "".join(fmt_val(v, fmt) for v in vals)
        print(line)

    for section_label, section_key in [("ALL", "all"), ("BRIDGE", "bridge"), ("COMPARISON", "comparison")]:
        counts = [report[section_key].get(k, {}).get("n", 0) for k in ordered_keys]
        if all(c == 0 for c in counts):
            continue

        print(f"\n{sep}")
        print(f"  {section_label} (n={counts[0] if counts else 0})")
        print(sep)
        print(hdr)
        print(dash)

        # Quality
        print("Quality:")
        print_row("  EM", "em", section=section_key)
        print_row("  ROUGE-L", "rouge_l", section=section_key)
        print_row("  Token F1", "token_f1", section=section_key)
        print_row("  LLM Correct", "llm_correct", section=section_key)
        print(dash)

        # Retrieval
        print("Retrieval:")
        print_row("  Recall@D", "recall_d", section=section_key)
        print_row("  Recall@D+D'", "recall_d_dp", section=section_key)
        print(dash)

        # Latency
        print("Latency:")
        print_row("  Retrieval (ms)", "retrieval_ms", fmt=".0f", section=section_key)
        print_row("  TTFT (ms)", "ttft_ms", fmt=".0f", section=section_key)
        print_row("  User TTFT (ms)", "user_ttft_ms", fmt=".0f", section=section_key)
        print_row("  Decode (ms)", "decode_ms", fmt=".0f", section=section_key)
        print_row("  Total gen (ms)", "total_gen_ms", fmt=".0f", section=section_key)
        print_row("  Decode (tok/s)", "tokens_per_sec", fmt=".1f", section=section_key)
        print_row("  Inject offset (ms)", "inject_offset_ms", fmt=".0f", section=section_key)
        print_row("  Frac before inject", "frac_before_inject", section=section_key)
        print(sep)

    return report


def main():
    p = argparse.ArgumentParser(description="Unified experiment report")
    p.add_argument("files", nargs="+", help="Result JSON files (one per method)")
    p.add_argument("--quality-dir", default=None,
                   help="Directory with quality eval JSONs (q_llm_correct, q_bertscore_f1)")
    p.add_argument("--output", default=None,
                   help="Save report as JSON")
    args = p.parse_args()

    # Filter out non-JSON and merged files
    files = [f for f in args.files if f.endswith(".json") and "merged" not in Path(f).stem]

    print(f"Input files: {len(files)}")
    for f in files:
        print(f"  {f}")
    if args.quality_dir:
        print(f"Quality dir: {args.quality_dir}")

    report = build_report(files, args.quality_dir)

    if report and args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nReport saved to {args.output}")


if __name__ == "__main__":
    main()
