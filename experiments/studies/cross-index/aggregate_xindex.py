"""Aggregate cross-bench results across 5 ANN families × 3 benchmarks.

Outputs one big paper-ready table.
"""
import json
import statistics as s
from pathlib import Path

FAMILIES = ["ivf", "hnsw", "lsh", "annoy", "flat"]  # for naming
BENCH_DIRS = {
    "ASQA":     ("results/asqa",         {"primary": "dr",       "name": "DR"}),
    "HotpotQA": ("results/hotpot_stream", {"primary": "f1",       "name": "F1"}),
    "MTRAG":    ("results/mtrag",        {"primary": "f1",       "name": "F1"}),
}

# File-name conventions (per family / variant)
FILE_PATTERNS = {
    # IVF / HNSW use different filename — only handle Annoy/Flat/LSH here for new families
    "lsh":   {"baseline": "lsh_baseline_n200.json",   "ours": "lsh_ours_n200.json",   "static_seq": "lsh_static_seq_n200.json"},
    "annoy": {"baseline": "annoy_baseline_n200.json", "ours": "annoy_ours_n200.json", "static_seq": "annoy_static_seq_n200.json"},
    "flat":  {"baseline": "flat_baseline_n200.json",  "ours": "flat_ours_n200.json",  "static_seq": "flat_static_seq_n200.json"},
}


def safe_load(p):
    if not Path(p).exists():
        return None
    with open(p) as f:
        return json.load(f)


def hotpot_em_f1(rows):
    """Pull pre-computed em / tok_f1 from row dicts."""
    em_vals = [r["em"] for r in rows if isinstance(r.get("em"), (int, float))]
    f1_vals = [r["tok_f1"] for r in rows if isinstance(r.get("tok_f1"), (int, float))]
    return em_vals, f1_vals


def aggregate_one(path, bench):
    rows = safe_load(path)
    if rows is None:
        return None
    rows = [r for r in rows if not r.get("is_warmup", False)]
    out = {"N": len(rows)}
    rec_d = [r["recall_d"] for r in rows if isinstance(r.get("recall_d"),(int,float))]
    rec_dp = [r["recall_d_dp"] for r in rows if isinstance(r.get("recall_d_dp"),(int,float))]
    out["R@D"]    = s.mean(rec_d) if rec_d else None
    out["R@D+D'"] = s.mean(rec_dp) if rec_dp else None
    if bench == "ASQA":
        dr_v = [r["dr"] for r in rows if isinstance(r.get("dr"),(int,float))]
        out["primary"] = ("DR", s.mean(dr_v) if dr_v else None)
    else:  # HotpotQA / MTRAG → EM + F1
        em_v, f1_v = hotpot_em_f1(rows)
        out["primary"] = ("F1", s.mean(f1_v))
        out["EM"]      = s.mean(em_v)
    ttft_v = [r["sp_user_ttft_ms"] for r in rows if isinstance(r.get("sp_user_ttft_ms"),(int,float))]
    dp_v   = [r["sp_dp_retrieved_ms"] for r in rows if isinstance(r.get("sp_dp_retrieved_ms"),(int,float))]
    tok_v  = [r["sp_tokens_before_inject"] for r in rows if isinstance(r.get("sp_tokens_before_inject"),(int,float))]
    out["TTFT"]    = s.mean(ttft_v) if ttft_v else None
    out["Dp_arr"]  = s.mean(dp_v)   if dp_v   else None
    out["tok_pre"] = s.mean(tok_v)  if tok_v  else None
    return out


print(f"\n{'fam':<6} {'bench':<9} {'variant':<11} {'N':>4} {'R@D':>6} {'R@D+':>6} {'prim':>6} {'EM':>5} {'TTFT':>6} {'Dp':>7} {'tok<i':>6}")
print("-" * 90)
for fam in ["lsh", "annoy", "flat"]:
    for bench, (bdir, _) in BENCH_DIRS.items():
        for v, fn in FILE_PATTERNS[fam].items():
            r = aggregate_one(f"{bdir}/{fn}", bench)
            if r is None:
                print(f"{fam:<6} {bench:<9} {v:<11}  MISSING")
                continue
            pname, pval = r["primary"]
            ps  = f"{pval*100:.2f}" if pval is not None else "----"
            ems = f"{r.get('EM',0)*100:.2f}" if 'EM' in r else "  -- "
            tts = f"{r['TTFT']:.1f}" if r.get('TTFT') is not None else "----"
            dps = f"{r['Dp_arr']:.1f}" if r.get('Dp_arr') is not None else "----"
            tks = f"{r['tok_pre']:.1f}" if r.get('tok_pre') is not None else "----"
            rdp_v = r["R@D+D'"]
            rd = f"{r['R@D']*100:.2f}" if r['R@D'] is not None else "----"
            rdp = f"{rdp_v*100:.2f}" if rdp_v is not None else "----"
            print(f"{fam:<6} {bench:<9} {v:<11} {r['N']:>4} {rd:>6} {rdp:>6} {ps:>6} {ems:>5} {tts:>6} {dps:>7} {tks:>6}")
    print()
