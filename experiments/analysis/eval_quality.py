"""
Advanced quality evaluation for HotpotQA RAG results.

Metrics:
  1. BERTScore       — semantic similarity (no LLM needed)
  2. LLM Correctness — binary judge: does generated answer match gold?
  3. RAGAS FactualCorrectness — structured factual claim verification
  4. RAGAS AnswerCorrectness  — combined factual + semantic score

Usage:
  # BERTScore only (no judge model needed):
  python scripts/eval_quality.py results/hotpot_fair/baseline_nd1.json --metrics bert

  # Full evaluation with local judge model:
  python scripts/eval_quality.py results/hotpot_fair/*.json \
      --judge-url http://localhost:8100/v1 \
      --metrics bert,llm_correct,ragas_factual,ragas_correct

  # Compare multiple result files side-by-side:
  python scripts/eval_quality.py results/hotpot_fair/{baseline,l4,skippad,static_ann,static_seq}_nd1.json \
      --judge-url http://localhost:8100/v1 --metrics bert,llm_correct

  # Limit examples for quick testing:
  python scripts/eval_quality.py results/hotpot_fair/baseline_nd1.json --max-examples 20
"""

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


# ── Auto-detect method prefix ─────────────────────────────────────────
def detect_answer_field(example: dict) -> str:
    """Find the generated answer field name (e.g. base_answer, l4_answer, mp_answer, answer)."""
    for key in example:
        if key.endswith("_answer") and key != "gold_answer":
            return key
    if "answer" in example:
        return "answer"
    raise ValueError(f"No answer field found. Keys: {list(example.keys())}")


def detect_gold_field(example: dict) -> str:
    """Find the gold/reference answer field name."""
    for key in ["gold_answer", "reference_answer", "gold"]:
        if key in example:
            return key
    # ASQA: use 'question' field as fallback indicator — no gold_answer stored
    raise ValueError(f"No gold answer field found. Keys: {list(example.keys())}")


def get_method_prefix(answer_field: str) -> str:
    """e.g. 'mp_answer' -> 'mp_', 'base_answer' -> 'base_'."""
    return answer_field.rsplit("answer", 1)[0]


def get_field(example: dict, prefix: str, suffix: str, default=None):
    """Get field with method prefix, e.g. get_field(ex, 'mp_', 'rouge_l')."""
    return example.get(f"{prefix}{suffix}", default)


# ── BERTScore ──────────────────────────────────────────────────────────
def compute_bertscore(predictions: list[str], references: list[str],
                      batch_size: int = 64) -> dict:
    """Compute BERTScore (P, R, F1) using microsoft/deberta-xlarge-mnli."""
    from bert_score import score as bert_score_fn

    P, R, F1 = bert_score_fn(
        predictions, references,
        model_type="microsoft/deberta-xlarge-mnli",
        batch_size=batch_size,
        verbose=True,
        device="cuda",
    )
    return {
        "bertscore_p": P.tolist(),
        "bertscore_r": R.tolist(),
        "bertscore_f1": F1.tolist(),
    }


# ── LLM Answer Correctness (custom judge) ─────────────────────────────
JUDGE_SYSTEM = """You are a precise answer-correctness judge for a question-answering task.
Given a question, a reference (gold) answer, and a generated answer, determine whether the generated answer is correct.

Rules:
- The generated answer may be verbose or contain full sentences. Focus ONLY on whether the core factual answer matches the reference.
- For entity questions (who/what/where): correct if the generated answer mentions the correct entity.
- For yes/no questions: correct if the same conclusion is reached.
- For numeric/date questions: correct if the value matches.
- Partial credit 0.5: if multiple facts needed and only some are correct.
- Score 0 if the answer says it cannot be determined, the documents don't contain the info, or gives a clearly wrong answer.

Respond with ONLY a JSON object: {"score": <0 or 0.5 or 1>, "reason": "<one sentence>"}"""

JUDGE_USER = """Question: {question}
Reference Answer: {gold_answer}
Generated Answer: {generated_answer}"""


def llm_judge_correctness(client, model: str, examples: list[dict],
                          batch_size: int = 20) -> list[dict]:
    """Call LLM judge for answer correctness. Returns list of {score, reason}."""
    results = []
    for i in range(0, len(examples), batch_size):
        batch = examples[i:i + batch_size]
        for ex in batch:
            gen_answer = ex.get("mp_answer", "").strip()
            # Truncate very long answers to first 500 chars for judge efficiency
            if len(gen_answer) > 500:
                gen_answer = gen_answer[:500] + "..."

            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": JUDGE_SYSTEM},
                        {"role": "user", "content": JUDGE_USER.format(
                            question=ex.get("query") or ex.get("question", ""),
                            gold_answer=ex["gold_answer"],
                            generated_answer=gen_answer,
                        )},
                    ],
                    temperature=0.0,
                    max_tokens=150,
                )
                text = response.choices[0].message.content.strip()
                # Parse JSON from response
                m = re.search(r'\{[^}]+\}', text)
                if m:
                    parsed = json.loads(m.group())
                    results.append({
                        "score": float(parsed.get("score", 0)),
                        "reason": parsed.get("reason", ""),
                    })
                else:
                    results.append({"score": 0.0, "reason": f"parse_error: {text[:100]}"})
            except Exception as e:
                results.append({"score": 0.0, "reason": f"error: {e}"})

        done = min(i + batch_size, len(examples))
        print(f"  LLM judge: {done}/{len(examples)}", flush=True)

    return results


# ── RAGAS metrics (v0.4.3 collection API) ─────────────────────────────
def compute_ragas_metrics(examples: list[dict], judge_url: str, model: str,
                          metrics_list: list[str],
                          batch_size: int = 20) -> dict:
    """Compute RAGAS metrics using local LLM via OpenAI-compatible API.

    Uses RAGAS 0.4.3 collection metrics (batch_score API) instead of the
    deprecated ragas.evaluate() which doesn't support InstructorLLM.
    Requires judge server with max_model_len >= 4096.
    """
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import FactualCorrectness, AnswerCorrectness
    from ragas.embeddings import HuggingFaceEmbeddings as RagasHFEmb

    async_client = AsyncOpenAI(api_key="not-needed", base_url=judge_url)
    ragas_llm = llm_factory(model, client=async_client, max_tokens=512)

    # Build metric objects
    metric_objects = {}
    if "ragas_factual" in metrics_list:
        metric_objects["factual_correctness"] = FactualCorrectness(llm=ragas_llm)
    if "ragas_correct" in metrics_list:
        emb = RagasHFEmb(model="BAAI/bge-large-en-v1.5")
        metric_objects["answer_correctness"] = AnswerCorrectness(
            llm=ragas_llm, embeddings=emb)

    if not metric_objects:
        return {}

    # Prepare inputs
    inputs = []
    for ex in examples:
        gen_answer = ex.get("mp_answer", "").strip()
        if len(gen_answer) > 500:
            gen_answer = gen_answer[:500] + "..."
        question = ex.get("query") or ex.get("question", "")
        inputs.append({
            "user_input": question,
            "response": gen_answer,
            "reference": ex["gold_answer"],
        })

    # Score each metric in batches
    results = {}
    for name, metric in metric_objects.items():
        print(f"  RAGAS {name}: scoring {len(inputs)} examples...")
        scores = []
        for i in range(0, len(inputs), batch_size):
            batch = inputs[i:i + batch_size]
            # FactualCorrectness only needs response + reference
            if name == "factual_correctness":
                batch_inputs = [{"response": b["response"], "reference": b["reference"]}
                                for b in batch]
            else:
                batch_inputs = batch
            batch_results = metric.batch_score(batch_inputs)
            scores.extend([r.value for r in batch_results])
            done = min(i + batch_size, len(inputs))
            print(f"    {done}/{len(inputs)}", flush=True)
        results[name] = scores
    return results


# ── Aggregate & Report ─────────────────────────────────────────────────
def aggregate_results(examples: list[dict], metric_columns: dict,
                      label: str) -> dict:
    """Compute mean metrics overall and by type (bridge/comparison)."""
    types = defaultdict(list)
    for i, ex in enumerate(examples):
        types["all"].append(i)
        types[ex.get("type", "unknown")].append(i)

    report = {"label": label, "n": len(examples)}
    for type_name, indices in sorted(types.items()):
        section = {}
        for col_name, values in metric_columns.items():
            vals = [values[i] for i in indices if values[i] is not None]
            if vals:
                section[col_name] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "n": len(vals),
                }
        report[type_name] = section
    return report


def print_comparison_table(all_reports: list[dict], metric_keys: list[str]):
    """Print a side-by-side comparison table."""
    # Header
    header = f"{'Method':<20}"
    for mk in metric_keys:
        header += f"  {mk:<14}"
    recall_hdr = "Recall@D+D'"
    header += f"  {recall_hdr:>12}"
    print(header)
    print("-" * len(header))

    for rpt in all_reports:
        row = f"{rpt['label']:<20}"
        section = rpt.get("all", {})
        for mk in metric_keys:
            if mk in section:
                row += f"  {section[mk]['mean']:<14.3f}"
            else:
                row += f"  {'—':<14}"
        # Add recall from existing data
        recall_key = "recall_d_dp"
        if recall_key in section:
            row += f"  {section[recall_key]['mean']:>12.3f}"
        else:
            row += f"  {'—':>12}"
        print(row)


# ── Main ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Advanced quality evaluation")
    parser.add_argument("result_files", nargs="+",
                        help="Result JSON files to evaluate")
    parser.add_argument("--metrics", default="bert,llm_correct",
                        help="Comma-separated metrics: bert,llm_correct,"
                             "ragas_factual,ragas_correct")
    parser.add_argument("--judge-url", default="http://localhost:8100/v1",
                        help="OpenAI-compatible API URL for judge model")
    parser.add_argument("--judge-model", default=None,
                        help="Model name (auto-detected from server if omitted)")
    parser.add_argument("--max-examples", type=int, default=0,
                        help="Limit examples per file (0 = all)")
    parser.add_argument("--output-dir", default="results/quality_eval",
                        help="Directory to save enriched results")
    parser.add_argument("--bertscore-batch", type=int, default=64,
                        help="BERTScore batch size")
    parser.add_argument("--kill-judge-after", action="store_true",
                        help="Kill the judge server process after evaluation completes")
    args = parser.parse_args()

    metrics = [m.strip() for m in args.metrics.split(",")]
    needs_llm = any(m in metrics for m in
                    ["llm_correct", "ragas_factual", "ragas_correct"])

    # Auto-detect judge model
    judge_model = args.judge_model
    client = None
    if needs_llm:
        from openai import OpenAI
        client = OpenAI(api_key="not-needed", base_url=args.judge_url)
        if not judge_model:
            try:
                models = client.models.list()
                judge_model = models.data[0].id
                print(f"Judge model: {judge_model}")
            except Exception as e:
                print(f"ERROR: Cannot connect to judge at {args.judge_url}: {e}")
                print("Start a judge model first, or use --metrics bert")
                sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    all_reports = []

    for result_file in args.result_files:
        print(f"\n{'='*60}")
        print(f"Evaluating: {result_file}")
        print(f"{'='*60}")

        with open(result_file) as f:
            examples = json.load(f)

        if args.max_examples > 0:
            examples = examples[:args.max_examples]

        # Auto-detect answer field and method prefix
        ans_field = detect_answer_field(examples[0])
        prefix = get_method_prefix(ans_field)
        print(f"  {len(examples)} examples, answer_field={ans_field}, prefix={prefix}")

        # Derive label from filename
        label = Path(result_file).stem

        # Collect all metric columns
        metric_columns = {}

        # Always include existing metrics + recall for comparison
        for suffix in ["em", "token_f1", "rouge_l"]:
            key = f"{prefix}{suffix}"
            metric_columns[key] = [ex.get(key) for ex in examples]
        metric_columns["recall_d"] = [ex.get("recall_d") for ex in examples]
        metric_columns["recall_d_dp"] = [ex.get("recall_d_dp") for ex in examples]

        # ── BERTScore ──
        if "bert" in metrics:
            print("\n  Computing BERTScore...")
            predictions = [ex.get(ans_field, "").strip()[:500] for ex in examples]
            references = [ex["gold_answer"] for ex in examples]
            bs = compute_bertscore(predictions, references,
                                   batch_size=args.bertscore_batch)
            metric_columns["bertscore_f1"] = bs["bertscore_f1"]
            metric_columns["bertscore_p"] = bs["bertscore_p"]
            metric_columns["bertscore_r"] = bs["bertscore_r"]

        # ── LLM Answer Correctness ──
        if "llm_correct" in metrics and client:
            print("\n  Computing LLM Answer Correctness...")
            # Normalize: put answer into mp_answer for the judge function
            for ex in examples:
                ex["mp_answer"] = ex.get(ans_field, "")
            t0 = time.time()
            judge_results = llm_judge_correctness(client, judge_model, examples)
            elapsed = time.time() - t0
            print(f"  Done in {elapsed:.1f}s "
                  f"({elapsed/len(examples)*1000:.0f}ms/example)")
            metric_columns["llm_correct"] = [r["score"] for r in judge_results]
            # Save reasons for debugging
            for i, ex in enumerate(examples):
                ex["_judge_reason"] = judge_results[i]["reason"]

        # ── RAGAS metrics ──
        ragas_metrics = [m for m in metrics if m.startswith("ragas_")]
        if ragas_metrics and needs_llm:
            for ex in examples:
                ex["mp_answer"] = ex.get(ans_field, "")
            print(f"\n  Computing RAGAS metrics: {ragas_metrics}")
            t0 = time.time()
            ragas_results = compute_ragas_metrics(
                examples, args.judge_url, judge_model, ragas_metrics)
            elapsed = time.time() - t0
            print(f"  Done in {elapsed:.1f}s")
            for col_name, values in ragas_results.items():
                if col_name not in ("user_input", "response", "reference"):
                    metric_columns[col_name] = values

        # ── Aggregate ──
        report = aggregate_results(examples, metric_columns, label)
        all_reports.append(report)

        # Print per-file summary
        print(f"\n  --- {label} ---")
        section = report.get("all", {})
        for mk in sorted(section.keys()):
            info = section[mk]
            print(f"    {mk:<20} {info['mean']:.4f} (std={info['std']:.4f}, n={info['n']})")

        # Save enriched results
        out_path = os.path.join(args.output_dir, Path(result_file).name)
        for i, ex in enumerate(examples):
            for col_name, values in metric_columns.items():
                if col_name not in ex and values[i] is not None:
                    ex[f"q_{col_name}"] = values[i]
        with open(out_path, "w") as f:
            json.dump(examples, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {out_path}")

    # ── Comparison table ──
    if len(all_reports) > 1:
        print(f"\n{'='*60}")
        print("COMPARISON TABLE")
        print(f"{'='*60}\n")

        # Determine which metric columns to show
        show_keys = []
        for mk in ["mp_em", "mp_rouge_l", "bertscore_f1", "llm_correct",
                    "factual_correctness", "answer_correctness"]:
            if any(mk in rpt.get("all", {}) for rpt in all_reports):
                show_keys.append(mk)

        print_comparison_table(all_reports, show_keys)

        # By type
        for type_name in ["bridge", "comparison"]:
            print(f"\n  [{type_name}]")
            header = f"  {'Method':<20}"
            for mk in show_keys:
                header += f"  {mk:<14}"
            print(header)
            for rpt in all_reports:
                row = f"  {rpt['label']:<20}"
                section = rpt.get(type_name, {})
                for mk in show_keys:
                    if mk in section:
                        row += f"  {section[mk]['mean']:<14.3f}"
                    else:
                        row += f"  {'—':<14}"
                print(row)

    # Save comparison report
    report_path = os.path.join(args.output_dir, "comparison_report.json")
    with open(report_path, "w") as f:
        json.dump(all_reports, f, indent=2, ensure_ascii=False)
    print(f"\nReport saved: {report_path}")

    # Kill judge server and all its GPU workers to free GPU memory
    if args.kill_judge_after and needs_llm:
        import re as _re
        import subprocess as _sp
        m = _re.search(r":(\d+)", args.judge_url)
        port = m.group(1) if m else "8100"
        print(f"\nKilling judge server (port {port}) and workers...")
        # Find PID of the process listening on the port, then kill it and
        # all its descendants (vLLM spawns GPU workers as child processes)
        r = _sp.run(["fuser", f"{port}/tcp"], capture_output=True, text=True)
        pid_str = r.stdout.strip()
        if pid_str:
            import time as _time
            root_pids = [int(p) for p in pid_str.split() if p.isdigit()]
            # Collect all descendant PIDs via pgrep -P (recursive)
            to_kill = list(root_pids)
            queue = list(root_pids)
            while queue:
                parent = queue.pop()
                ch = _sp.run(["pgrep", "-P", str(parent)],
                             capture_output=True, text=True)
                children = [int(p) for p in ch.stdout.split() if p.strip().isdigit()]
                to_kill.extend(children)
                queue.extend(children)
            # SIGTERM first, then SIGKILL
            for pid in to_kill:
                _sp.run(["kill", "-TERM", str(pid)], capture_output=True)
            _time.sleep(2)
            for pid in to_kill:
                _sp.run(["kill", "-KILL", str(pid)], capture_output=True)
            print(f"  Killed {len(to_kill)} process(es).")
        else:
            print("  No process found on port.")


if __name__ == "__main__":
    main()
