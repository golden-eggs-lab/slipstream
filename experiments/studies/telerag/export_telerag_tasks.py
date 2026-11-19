#!/usr/bin/env python3
"""Export the Experiment 1 questions of NQ / TriviaQA / HotpotQA / ASQA / MTRAG for the TeleRAG e2e driver.

Selection follows each eval script exactly (eval_nq.py, eval_triviaqa.py,
eval_hotpot_stream.py --type bridge, eval_asqa.py, eval_mtrag_stream.py
--multi-turn), so idx i here is idx i in the Experiment 1 result files. Each line carries the retrieval query ("question", also the HyDE input),
the chat history before it (MTRAG) and the gold fields the Slipstream scorers
need. The export is checked against the questions recorded in the Experiment 1
qwen-32b static_seq results.

Output: data/telerag_tasks/{nq_open,triviaqa,hotpot_stream,asqa,mtrag}.jsonl
"""
import json
import os

import datasets

MTRAG_GEN_TASKS = "mt-rag-benchmark/human/generation_tasks/RAG.jsonl"   # as in eval_mtrag_stream.py

OUT = "data/telerag_tasks"
N = 500


def nq():
    for i, ex in enumerate(list(datasets.load_dataset("nq_open", split="validation"))[:N]):
        ga = ex["answer"]
        yield {"idx": i, "question": ex["question"],
               "gold_answers": ga if isinstance(ga, list) else [str(ga)]}


def triviaqa():
    examples = list(datasets.load_dataset("trivia_qa", "rc.nocontext", split="validation"))
    import random
    for i, ex in enumerate(random.Random(42).sample(examples, N)):
        ans = ex.get("answer") or {}
        golds = []
        if isinstance(ans, dict):
            if ans.get("value"):
                golds.append(ans["value"])
            golds.extend(ans.get("aliases") or [])
        elif isinstance(ans, list):
            golds = list(ans)
        elif ans:
            golds = [str(ans)]
        yield {"idx": i, "question": ex["question"], "gold_answers": golds}


def hotpot():
    examples = [ex for ex in datasets.load_dataset("hotpot_qa", "fullwiki", split="validation")
                if ex["type"] == "bridge"][:N]
    for i, ex in enumerate(examples):
        yield {"idx": i, "question": ex["question"], "gold_answer": ex["answer"],
               "gold_titles": list(set(ex["supporting_facts"]["title"]))}


def asqa():
    for i, ex in enumerate(list(datasets.load_dataset("din0s/asqa", split="dev"))[:N]):
        yield {"idx": i, "question": ex["ambiguous_question"],
               "gold_titles": [wp["title"] for wp in ex["wikipages"]],
               "annotations": ex["annotations"], "qa_pairs": ex["qa_pairs"]}


def mtrag():
    with open(MTRAG_GEN_TASKS) as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    examples = [t for t in tasks if 'ANSWERABLE' in t.get('Answerability', [''])[0]
                and 'UN' not in t.get('Answerability', [''])[0]]
    examples = sorted(examples, key=lambda t: (t.get("conversation_id", ""), t.get("turn", 0)))[:N]
    role = {"user": "user", "agent": "assistant"}
    for i, ex in enumerate(examples):
        msgs = ex.get("input", [])
        last = max((j for j, m in enumerate(msgs) if m["speaker"] == "user"), default=None)
        if last is None:
            continue
        gold = ex["targets"][0]["text"] if ex.get("targets") else ""
        question = msgs[last]["text"]
        if not question or not gold:
            continue
        yield {"idx": i, "question": question,
               "history": [{"role": role[m["speaker"]], "content": m["text"]}
                           for m in msgs[:last] if m["speaker"] in role],
               "gold_answer": gold,
               "gold_doc_ids": [c["document_id"] for c in ex.get("contexts", [])
                                if c.get("reference") is True],
               "conv_id": ex.get("conversation_id", "")}


def main():
    os.makedirs(OUT, exist_ok=True)
    for bench, gen in [("nq_open", nq), ("triviaqa", triviaqa), ("hotpot_stream", hotpot),
                       ("asqa", asqa), ("mtrag", mtrag)]:
        rows = list(gen())
        ref = {}
        with open(f"results/exp1_main_e2e/{bench}__static_seq__qwen-32b__warm.jsonl") as f:
            for line in f:
                r = json.loads(line)
                ref[int(r["idx"])] = r["question"]
        same = sum(ref.get(r["idx"]) == r["question"] for r in rows)
        print(f"{bench}: {len(rows)} tasks; question matches Experiment 1 at the same idx for "
              f"{same}/{len(rows)} (Experiment 1 file has {len(ref)})")
        with open(f"{OUT}/{bench}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
