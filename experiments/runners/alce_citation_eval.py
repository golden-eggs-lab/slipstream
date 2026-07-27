#!/usr/bin/env python
"""ALCE Citation Precision/Recall eval — post-hoc, runs on existing ASQA jsonl.

STATUS: STUB. Implementation requires deciding on:
  1. **Judge model**: use the same vLLM engine (single-process) or hit an
     external API (e.g., Claude, OpenAI). The ALCE paper uses GPT-3.5/4 +
     T5-NLI; this stub assumes a local LLM-as-judge.
  2. **Citation format**: extract [N] / [1,2] markers from answers (regex);
     map N → d_doc_ids[N-1] (or all_ids[N-1]).
  3. **Support judgment**: for each (claim, cited_doc), ask judge "does this
     doc support this claim?" — yes/no. Citation precision = (#valid_cite /
     #all_cite); citation recall = (#claims_with_any_valid_cite / #claims).

Why deferred:
  - Adds ~10-20 min/cell of post-hoc judgment overhead
  - Needs a separate judge configuration to avoid contaminating the main eval
  - Standard ALCE pipeline uses GPT-4o; if we use a local 8B judge, results
    are not directly comparable to other ALCE papers
  - User decision needed: judge model + post-hoc cost budget

For Phase 1 main run, we report DR, ROUGE-L, Disambig EM (already in
eval_asqa.py output). Citation metrics are supplementary and can be added
after main results are in.

To implement: see ALCE paper § 4.2 (Liu et al. 2023, "Enabling Large Language
Models to Generate Text with Citations"). Reference impl:
  https://github.com/princeton-nlp/ALCE/blob/main/eval.py
"""
import argparse
import json
import re
import sys
from pathlib import Path


CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def extract_citations(text: str) -> list[int]:
    """Pull [N] citation markers from generated answer.
    Returns 1-indexed list (matching Document N: convention)."""
    cites = []
    for m in CITATION_PATTERN.finditer(text):
        for n in m.group(1).split(","):
            try:
                cites.append(int(n.strip()))
            except ValueError:
                pass
    return cites


def coverage_proxy(record: dict) -> dict:
    """Cheap proxy without LLM judge:
       - n_citations: total [N] markers in answer
       - cite_in_d: fraction of cites whose N maps to a doc in d_doc_ids/dp_doc_ids
       - cite_uniqueness: distinct docs / total cites (high = diverse citations)
    """
    text = record.get("answer", "") or ""
    cites = extract_citations(text)
    all_ids = (record.get("d_doc_ids") or []) + (record.get("dp_doc_ids") or [])
    n_docs = len(all_ids)
    valid = [c for c in cites if 1 <= c <= n_docs]
    distinct = len(set(valid))
    return {
        "n_citations": len(cites),
        "n_valid_citation_indices": len(valid),
        "frac_valid_indices": len(valid) / len(cites) if cites else 0.0,
        "distinct_cited_docs": distinct,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_jsonl", type=Path,
                    help="ASQA results jsonl with 'answer' field")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--mode", choices=["proxy", "llm-judge"], default="proxy",
                    help="proxy = no LLM (cheap); llm-judge = TBD")
    args = ap.parse_args()

    if args.mode == "llm-judge":
        print("ERROR: llm-judge mode not yet implemented. Use --mode proxy "
              "for now. See module docstring for plan.", file=sys.stderr)
        sys.exit(2)

    out_path = args.output or args.input_jsonl.with_suffix(".alce.jsonl")

    n = 0
    with open(args.input_jsonl) as fin, open(out_path, "w") as fout:
        for line in fin:
            if not line.strip():
                continue
            r = json.loads(line)
            r.update(coverage_proxy(r))
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1

    print(f"Wrote {n} records with coverage proxy → {out_path}")
    print("NOTE: This is a PROXY (no LLM judge). For paper-quality ALCE "
          "Citation Precision/Recall, implement --mode llm-judge.")


if __name__ == "__main__":
    main()
