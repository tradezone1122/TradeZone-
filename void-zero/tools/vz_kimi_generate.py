#!/usr/bin/env python3
"""VOID ZERO — greedy generation with the REAL Kimi K3.1 (all 93 layers, real weights streamed from the pinned
checkpoint revision), CPU execution path of tools/vz_kimi_real.py. Labels: MEASURED-CPU.

    python3 tools/vz_kimi_generate.py --prompt "The capital of France is" --new 3 --out results/kimi_k31/gen_paris.json

Prefill of the whole prompt in one forward (all positions), then one forward per generated token, re-using the
carried state (KDA conv + recurrent state, MLA latent cache, DSA index-key cache). Every forward re-streams the dense
weights (~112 GB: there is no disk to cache them) plus the experts the router selects.
Output JSON: tokens, decoded text, top-10 logits per step, per-layer trace (bytes, seconds, experts, hidden RMS),
routing of every layer / position, peak RSS, streaming statistics; tensor SHA-256 list -> <out>.sha256.json.gz.
"""
import argparse
import gzip
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vz_kimi_real as R  # noqa: E402
import vz_kimi_tok as TK  # noqa: E402


def top(lg, tok, n=10):
    i = np.argsort(-lg)[:n]
    return [dict(id=int(j), logit=float(lg[j]), text=tok.decode([int(j)])) for j in i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--new", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-bos", action="store_true")
    a = ap.parse_args()
    tok = TK.KimiTokenizer()
    ids = tok.encode(a.prompt, bos=not a.no_bos)
    m = R.KimiReal(max_seq=len(ids) + a.new + 8)
    res = dict(label="MEASURED-CPU: real Kimi K3.1 weights (moonshotai/Kimi-K3.1-Pro @ " + R.HUB.REV + "), streamed by "
                     "HTTP range reads; VOID C kernels + VOID MXFP4 matmul + fp32 BF16 products; greedy decoding",
               prompt=a.prompt, prompt_ids=ids, steps=[], started=time.strftime("%Y-%m-%d %H:%M:%S"))

    def save():
        res["trace"] = m.trace
        res["routes"] = {f"{l}@{p}": v for (l, p), v in m.routes.items()}
        res["dsa_selected"] = {str(k): v for k, v in m.sel.items()}
        res["hub"] = m.hub.stats()
        res["max_rss_mb"] = R.rss_mb()
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(a.out + ".tmp", a.out)
        with gzip.open(a.out[:-5] + ".sha256.json.gz", "wt") as f:
            json.dump(m.hub.sha, f)

    gen = []
    feed = ids
    for s in range(a.new):
        t0 = time.time()
        lg = m.forward(feed)[-1]
        nxt = int(np.argmax(lg))
        gen.append(nxt)
        res["steps"].append(dict(step=s, fed=feed, pos_after=m.pos, next_id=nxt, next_text=tok.decode([nxt]),
                                 seconds=round(time.time() - t0, 1), finite=bool(np.isfinite(lg).all()),
                                 top10=top(lg, tok)))
        res["generated_ids"] = gen
        res["text"] = a.prompt + tok.decode(gen)
        print(f"step {s}: {nxt} {tok.decode([nxt])!r}  ({time.time() - t0:.0f} s)  text={res['text']!r}", flush=True)
        save()
        feed = [nxt]
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()


if __name__ == "__main__":
    main()
