#!/usr/bin/env python3
"""RoPE-shift justification study (STANDALONE — pure HF transformers, touches NO vLLM/eval code;
only READ-imports helpers). Justifies reserving padding vs naively splicing D' between D and Q.

Same D+Q as Exp1 NQ (docs from d_doc_ids, standard RAG prompt). NO D' is injected — we only
manipulate positions to reproduce the three RoPE regimes:

  A  baseline        prompt [D][Q] at natural positions, decode from L.            (clean)
  B' skippad-correct Q baked SHIFTED to [nd+off ..] (gap), decode from nd+off+nq.   (consistent → lossless)
  B  naive-splice    Q baked NATURAL [nd..], decode from L+off (RoPE mismatch).     (stale → collapse)

B' vs B isolates the cause: same decode position, differ only in whether Q's KV is baked at its
final (B') or stale (B) position. If B collapses and B'≈A, the SHIFT is harmless — only the
STALENESS is fatal → reserving padding (keeps Q consistent) is justified.

Impl: cache_position stays contiguous (correct cache slots); position_ids carries the RoPE
positions (gapped for B' prefill, shifted for B decode). Greedy decode, substring EM.

Usage: python scripts/rope_shift.py [N] [OFFSET] [GPU]
"""
import sys, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from eval_common import _split_rag_prompt          # READ-only reuse (D_ids, Q_ids builder)
from eval_nq import load_text_map, fetch_texts, em_against_any

N       = int(sys.argv[1]) if len(sys.argv) > 1 else 500
OFFSET  = int(sys.argv[2]) if len(sys.argv) > 2 else 512
GPU     = sys.argv[3] if len(sys.argv) > 3 else "0"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU
MODEL   = "/path/to/hf_cache/hub/models--Qwen--Qwen2.5-32B-Instruct"
EXP1    = "/path/to/RAG/results/exp1_main_e2e/nq_open__baseline__qwen-32b__warm.jsonl"
TEXTS   = "/path/to/RAG/data/faiss_wiki/texts.jsonl"
MAXNEW  = 48


def snap(p):
    d = os.path.join(p, "snapshots")
    return os.path.join(d, os.listdir(d)[0]) if os.path.isdir(d) else p


def main():
    print(f"[cfg] N={N} OFFSET={OFFSET} GPU={GPU}", flush=True)
    tok = AutoTokenizer.from_pretrained(snap(MODEL))
    model = AutoModelForCausalLM.from_pretrained(snap(MODEL), torch_dtype=torch.float16,
                                                 device_map={"": 0}).eval()
    dev = model.device
    eos = tok.eos_token_id
    text_map = load_text_map(TEXTS)

    rows = [json.loads(l) for l in open(EXP1) if l.strip()]
    rows = [r for r in rows if not r.get("is_warmup")][:N]

    @torch.no_grad()
    def generate(input_ids, prompt_pos, decode_start):
        """prompt_pos: LongTensor[L] RoPE positions for the prompt. decode_start: RoPE pos of 1st
        generated token. cache_position stays contiguous (0..L-1 then L,L+1,...)."""
        L = input_ids.shape[1]
        ids = input_ids.to(dev)
        cache_pos = torch.arange(L, device=dev)
        out = model(input_ids=ids, position_ids=prompt_pos.unsqueeze(0).to(dev),
                    cache_position=cache_pos, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1)
        gen = []
        for step in range(MAXNEW):
            t = nxt.item()
            if t == eos:
                break
            gen.append(t)
            pos = torch.tensor([[decode_start + step]], device=dev)
            cp = torch.tensor([L + step], device=dev)
            out = model(input_ids=nxt.view(1, 1), position_ids=pos, cache_position=cp,
                        past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1)
        return tok.decode(gen, skip_special_tokens=True).strip()

    def degen(t):
        """repetition/degeneration flag: short distinct-word ratio (catches 'TheTheThe' collapse)."""
        w = t.split()
        if len(w) < 8:
            return len(w) < 2                        # empty/near-empty = degenerate
        return (len(set(w)) / len(w)) < 0.5

    agg = {"A": [], "Bp": [], "B": []}
    deg = {"A": [], "Bp": [], "B": []}
    outs = []
    samples = []
    for i, r in enumerate(rows):
        docs = fetch_texts(text_map, r.get("d_doc_ids", []))
        if not docs:
            continue
        ctx_ids, q_ids = _split_rag_prompt(tok, docs, r["question"])
        nd, nq = len(ctx_ids), len(q_ids)
        input_ids = torch.tensor([ctx_ids + q_ids])
        L = nd + nq
        gold = r.get("gold_answers", [])

        posA = torch.arange(L)                                              # contiguous
        posBp = torch.cat([torch.arange(nd), torch.arange(nd + OFFSET, nd + OFFSET + nq)])  # gap before Q
        # A: natural,           decode from L
        # B': Q baked shifted,  decode from nd+OFFSET+nq  (consistent)
        # B: Q baked natural,   decode from L+OFFSET      (mismatch)
        aA = generate(input_ids, posA, L)
        aBp = generate(input_ids, posBp, nd + OFFSET + nq)
        aB = generate(input_ids, posA, L + OFFSET)
        for k, a in (("A", aA), ("Bp", aBp), ("B", aB)):
            agg[k].append(1.0 if em_against_any(a, gold) else 0.0)
            deg[k].append(1.0 if degen(a) else 0.0)
        outs.append({"q": r["question"], "gold": gold, "A": aA, "Bp": aBp, "B": aB})
        if i < 6:
            samples.append((r["question"], gold[:2], aA[:80], aBp[:80], aB[:80]))
        if (i + 1) % 50 == 0:
            m = {k: sum(v) / len(v) for k, v in agg.items() if v}
            g = {k: sum(v) / len(v) for k, v in deg.items() if v}
            print(f"  [{i+1}/{len(rows)}] EM A={m['A']:.3f} B'={m['Bp']:.3f} B={m['B']:.3f} | "
                  f"degen A={g['A']:.3f} B'={g['Bp']:.3f} B={g['B']:.3f}", flush=True)

    print("\n=== SAMPLES (Q | gold | A | B'(skippad) | B(splice)) ===")
    for q, g, a, bp, b in samples:
        print(f"Q: {q[:70]}\n  gold={g}\n  A : {a}\n  B': {bp}\n  B : {b}\n")
    n = len(agg["A"])
    print(f"=== N={n}, OFFSET={OFFSET} ===")
    print(f"  {'config':42s}   EM      degen%")
    for k, lab in (("A", "A  baseline (natural)"), ("Bp", "B' skippad-correct (shift+consistent)"),
                   ("B", "B  naive-splice (shift+stale)")):
        print(f"  {lab:42s}: {sum(agg[k])/n:.4f}  {100*sum(deg[k])/n:.1f}%")
    out = f"/path/to/RAG/results/exp_rope_shift_off{OFFSET}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"N": n, "offset": OFFSET, "em": {k: sum(v)/n for k, v in agg.items()},
               "degen": {k: sum(v)/n for k, v in deg.items()}}, open(out, "w"), indent=2)
    json.dump(outs, open(out.replace(".json", "_outputs.json"), "w"), indent=2, ensure_ascii=False)
    print(f"wrote {out} + _outputs.json")


if __name__ == "__main__":
    main()
