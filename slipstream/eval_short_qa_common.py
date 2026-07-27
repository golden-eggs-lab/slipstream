"""Shared helpers for short-answer QA evals (NQ-open, TriviaQA).

These benches use:
  - Wikipedia retrieval (data/faiss_wiki/index.ivf)
  - CoT prompt (decode otherwise too short for Branch ④)
  - EM (and F1) against multiple gold answers
"""
import os
import re
import string
from collections.abc import Iterable


# ─────────────────────────────────────────────────────────────────────────────
# Answer normalization + CoT extraction
# ─────────────────────────────────────────────────────────────────────────────

def normalize_answer(s: str) -> str:
    """Standard SQuAD/NQ normalization: lowercase, strip articles + punct."""
    def rm_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text):
        return " ".join(text.split())
    def rm_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(rm_articles(rm_punc(lower(s or ""))))


# Priority-ordered: line-anchored "Answer:" patterns first (most reliable),
# then "the/final answer is X" anywhere (LAST occurrence). Old extractor used
# `pat.search()` which returned the FIRST match — broke on CoT preambles like
# "to answer this question, we need to look at...". Fix: use finditer + [-1].
_COT_FINAL_PATTERNS_V2 = [
    re.compile(r"(?i)\n\s*Answer[:\s]+(.+?)(?:\n|\Z)"),
    re.compile(r"(?i)(?:^|\.\s)Answer\s+is[:\s]+(.+?)(?:[.\n]|\Z)"),
    re.compile(r"(?i)(?:^|\.\s)(?:so|therefore|thus)[,]?\s+(?:the\s+)?answer\s+is[:\s]+(.+?)(?:[.\n]|\Z)"),
    re.compile(r"(?i)\bfinal answer[:\s]+(.+?)(?:[.\n]|\Z)"),
    re.compile(r"(?i)\bthe\s+answer\s+is[:\s]+(.+?)(?:[.\n]|\Z)"),
    re.compile(r"(?i)\bAnswer[:\s]+(.+?)(?:[.\n]|\Z)"),
]


def extract_cot_answer(response: str) -> str:
    """Pull final factoid answer out of a CoT response.

    Tries (in order):
      1. Line-anchored "\\nAnswer: X" (preferred, matches our CoT system prompt)
      2. ". Answer is X" / ". So the answer is X" / "final answer: X"
      3. "the answer is X" / "Answer: X" anywhere — LAST occurrence only
         (CRITICAL: must use LAST not FIRST — large-model CoT often starts
          with "to answer this question, we need to look at..." which would
          otherwise match and steal the extracted text.)
      4. Fallback: last non-empty line of the response
    Returns the raw extracted string (caller normalizes for comparison)."""
    if not response:
        return ""
    for pat in _COT_FINAL_PATTERNS_V2:
        matches = list(pat.finditer(response))
        if matches:
            return matches[-1].group(1).strip().strip('"\'.,:').strip()
    # Fallback: last non-empty line
    lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
    return lines[-1] if lines else response.strip()


def em_against_any(pred: str, golds: list[str]) -> float:
    """EM = 1 if normalized pred matches any normalized gold (substring or exact)."""
    if not golds:
        return 0.0
    np = normalize_answer(pred)
    if not np:
        return 0.0
    for g in golds:
        ng = normalize_answer(g)
        if ng and (np == ng or np in ng or ng in np):
            return 1.0
    return 0.0


def f1_against_best(pred: str, golds: list[str]) -> float:
    """Best token-F1 across all gold answers."""
    if not golds:
        return 0.0
    np_tokens = normalize_answer(pred).split()
    best = 0.0
    for g in golds:
        ng_tokens = normalize_answer(g).split()
        if not np_tokens or not ng_tokens:
            continue
        common = set(np_tokens) & set(ng_tokens)
        if not common:
            continue
        precision = len(common) / len(np_tokens)
        recall    = len(common) / len(ng_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        if f1 > best:
            best = f1
    return best


# ─────────────────────────────────────────────────────────────────────────────
# CoT prompt template (overrides eval_common._RAG_Q_INFIX when CoT enabled)
# ─────────────────────────────────────────────────────────────────────────────

def make_cot_split_fn():
    """Build a split_fn closure that wraps eval_common._split_rag_prompt with
    a CoT-style question infix ("Let's think step by step. ... Final answer: X").

    Used by NQ/TriviaQA to extend decode length so Branch ④ can inject D'.
    """
    import eval_common

    _COT_Q_INFIX = (
        "\n\nAnswer the question based on the documents above. "
        "Think step by step briefly, then on the LAST line write "
        '"Answer: <your concise answer>".\n\n'
        "Question: {query}\nReasoning:")
    _COT_SYSTEM = (
        "You are a helpful assistant. Use the provided documents to answer. "
        "Always end your response with a line of the form 'Answer: X' where X "
        "is a concise factoid answer (a name, date, place, etc., not a sentence).")

    _SENTINEL = "<<<DOCS>>>"

    def split_fn(tokenizer, docs, query):
        ctx_text = "\n\n".join(
            f"Document {i+1}:\n{d['text']}" for i, d in enumerate(docs))
        if not eval_common.USE_CHAT_TEMPLATE:
            q_text = (f"Answer the question based on the documents.\n\n"
                      f"Question: {query}\nReasoning (then 'Answer: X'):")
            ctx_ids = tokenizer.encode(ctx_text, add_special_tokens=False)
            q_ids   = tokenizer.encode(q_text,   add_special_tokens=False)
            return ctx_ids, q_ids
        q_infix  = _COT_Q_INFIX.format(query=query)
        messages = [{"role": "system", "content": _COT_SYSTEM},
                    {"role": "user",   "content": _SENTINEL + q_infix}]
        template_str = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False)
        pre, post = template_str.split(_SENTINEL)
        ctx_ids = (tokenizer.encode(pre,      add_special_tokens=False) +
                   tokenizer.encode(ctx_text, add_special_tokens=False))
        q_ids   =  tokenizer.encode(post,     add_special_tokens=False)
        return ctx_ids, q_ids

    return split_fn
