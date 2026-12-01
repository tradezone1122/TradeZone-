#!/usr/bin/env python3
"""VOID ZERO — end-to-end text generation (tokenise -> prefill -> KV cache -> decode -> detokenise).

    python3 tools/vz_generate.py --hf <hf_dir> --vzm model.vzm --prompt "..." [--max-new 64]
                                 [--temperature 0] [--top-p 0.9] [--seed 1] [--mode ram|stream]
    python3 tools/vz_generate.py --hf <hf_dir> --vzm model.vzm --suite [--compare-torch] --out file.json

--suite runs a fixed set of prompts at three context lengths (short / ~512 / ~1500 tokens, the long
ones built from WikiText-2) with greedy decoding and two sampled runs, and with --compare-torch also
generates with the PyTorch reference (greedy) for a token-by-token comparison.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_lib  # noqa: E402

SHORT = ["The capital of France is", "def is_prime(n):", "Photosynthesis is the process by which",
         "Once upon a time, in a small village,", "الذكاء الاصطناعي هو"]


def long_prompt(tok, n, wiki):
    import pyarrow.parquet as pq
    text = "\n\n".join(pq.read_table(wiki).column("text").to_pylist())
    ids = tok.encode(text).ids[5000:5000 + n]
    return tok.decode(ids)


def torch_greedy(hf, prompts_ids, n):
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(4)
    m = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32, attn_implementation="eager").eval()
    outs = []
    with torch.no_grad():
        for ids in prompts_ids:
            o = m.generate(torch.tensor([ids]), max_new_tokens=n, do_sample=False, pad_token_id=m.config.eos_token_id)
            outs.append(o[0, len(ids):].tolist())
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--vzm", required=True)
    ap.add_argument("--prompt")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--mode", choices=["ram", "stream"], default="ram")
    ap.add_argument("--suite", action="store_true")
    ap.add_argument("--compare-torch", action="store_true")
    ap.add_argument("--wiki", default="/home/user/models/data/wikitext2-test.parquet")
    ap.add_argument("--out")
    a = ap.parse_args()

    tok = vz_lib.load_tokenizer(a.hf)
    mode = vz_lib.MODE_STREAM if a.mode == "stream" else vz_lib.MODE_RAM
    m = vz_lib.Model(a.vzm, mode=mode, max_seq=2048)
    stop = {m.h.eos}
    if not a.suite:
        text, ids, out, t = vz_lib.generate(m, tok, a.prompt, a.max_new, a.temperature, a.top_p, a.seed, stop)
        print(a.prompt + text)
        print(f"\n[{t['prompt_tokens']} prompt tokens, {t['new_tokens']} new, TTFT {t['ttft_s'] * 1e3:.0f} ms, "
              f"decode {t['new_tokens'] / t['decode_s']:.1f} tok/s]", file=sys.stderr)
        return

    cases = [("short", p) for p in SHORT] + [("ctx~512", long_prompt(tok, 512, a.wiki)),
                                             ("ctx~1500", long_prompt(tok, 1500, a.wiki))]
    runs = []
    for kind, p in cases:
        for temp, seed in ((0.0, 0), (0.8, 1), (0.8, 2)):
            text, ids, out, t = vz_lib.generate(m, tok, p, a.max_new, temp, a.top_p, seed, stop)
            runs.append(dict(kind=kind, prompt=p if kind == "short" else p[:120] + "...",
                             temperature=temp, seed=seed, output=text, output_ids=out, **t))
            print(f"[{kind} T={temp} seed={seed}] {len(ids)} tok prompt -> {text[:100]!r}")
    if a.compare_torch:
        greedy = [r for r in runs if r["temperature"] == 0.0]
        ref = torch_greedy(a.hf, [tok.encode(c[1]).ids for c in cases], a.max_new)
        for r, rid in zip(greedy, ref):
            n = min(len(r["output_ids"]), len(rid))
            same = next((i for i in range(n) if r["output_ids"][i] != rid[i]), n)
            r["torch_output"] = tok.decode(rid)
            r["identical_prefix_tokens"] = same
            print(f"[compare {r['kind']}] identical first {same}/{n} tokens")
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(dict(file=os.path.basename(a.vzm), mode=a.mode, max_new=a.max_new, runs=runs), open(a.out, "w"),
                  indent=1, ensure_ascii=False)
    m.close()


if __name__ == "__main__":
    main()
