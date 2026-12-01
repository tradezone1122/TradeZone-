#!/usr/bin/env python3
"""Reference timing of the PyTorch/transformers implementation (float32, KV cache, greedy), using the
same WikiText-2 prompt as `vz_eval.py perf`, so FP32 decode speed can be compared like for like."""
import argparse, json, os, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_eval, vz_lib  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--hf", required=True); ap.add_argument("--prompt-len", type=int, default=128)
ap.add_argument("--gen", type=int, default=64); ap.add_argument("--out")
a = ap.parse_args()
torch.set_num_threads(4)
tok = vz_lib.load_tokenizer(a.hf)
ids = vz_eval.wikitext_ids(tok, a.prompt_len, vz_eval.WIKI)
m = AutoModelForCausalLM.from_pretrained(a.hf, dtype=torch.float32, attn_implementation="eager").eval()
res = []
with torch.no_grad():
    for rep in range(2):
        t0 = time.perf_counter()
        out = m(torch.tensor([ids]), use_cache=True)
        ttft = time.perf_counter() - t0
        past, nxt, lat = out.past_key_values, int(out.logits[0, -1].argmax()), []
        for _ in range(a.gen):
            t1 = time.perf_counter()
            out = m(torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
            lat.append(time.perf_counter() - t1)
            past, nxt = out.past_key_values, int(out.logits[0, -1].argmax())
        res.append(dict(ttft_s=ttft, prefill_tok_s=len(ids) / ttft, decode_tok_s=a.gen / sum(lat),
                        decode_ms_mean=float(np.mean(lat)) * 1e3))
r = dict(engine=f"transformers {__import__('transformers').__version__} / torch {torch.__version__} fp32 eager, 4 threads",
         prompt_tokens=len(ids), gen=a.gen, runs=res)
print(json.dumps(r, indent=1))
if a.out: json.dump(r, open(a.out, "w"), indent=1)
