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
    ap.add_argument("--capture-mla", action="store_true", help="save per-head MLA q / K / V (<out>.mla.npz) for HDL replay")
    ap.add_argument("--prefill-only", action="store_true", help="one forward over the prompt; logits of every position")
    ap.add_argument("--pack", choices=("q8", "q4"), help="SPEED-B1: dense BF16 matrices as VOID Q8G64 / Q4G64 (tools/vz_kimi_pack.py)")
    ap.add_argument("--keep", type=int, default=8, help="with --pack: outlier input channels kept exact per matrix")
    ap.add_argument("--store", help="with --pack: PackStore directory on the SSD; packed tensors found there are read "
                                    "instead of the BF16 originals, missing ones are packed once and written there")
    ap.add_argument("--checkpoint", help="VOID RESUME: execution checkpoint prefix; state saved after the prefill and after "
                                         "every generated token (atomic, SHA-256 verified)")
    ap.add_argument("--resume", action="store_true", help="continue from the last committed --checkpoint")
    a = ap.parse_args()
    if a.resume and not a.checkpoint:
        ap.error("--resume needs --checkpoint")
    tok = TK.KimiTokenizer()
    ids = tok.encode(a.prompt, bos=not a.no_bos)
    if a.store and not a.pack:
        ap.error("--store needs --pack")
    if a.pack:
        import vz_kimi_pack as KP
        st = KP.PackStore(a.store) if a.store else None
        m = KP.KimiPacked(fmt=a.pack, keep=a.keep, store=st, max_seq=len(ids) + a.new + 8, capture_mla=a.capture_mla)
    else:
        m = R.KimiReal(max_seq=len(ids) + a.new + 8, capture_mla=a.capture_mla)
    res = dict(label=("SPEED-B1 " + a.pack.upper() + "G64 dense pack + outlier split; " if a.pack else "") + "MEASURED-CPU: real Kimi K3.1 weights (moonshotai/Kimi-K3.1-Pro @ " + R.HUB.REV + "), streamed by "
                     "HTTP range reads; VOID C kernels + VOID MXFP4 matmul + fp32 BF16 products; greedy decoding",
               prompt=a.prompt, prompt_ids=ids, steps=[], started=time.strftime("%Y-%m-%d %H:%M:%S"))

    def save():
        res["trace"] = m.trace
        res["routes"] = {f"{l}@{p}": v for (l, p), v in m.routes.items()}
        res["dsa_selected"] = {str(k): v for k, v in m.sel.items()}
        res["hub"] = m.hub.stats()
        res["max_rss_mb"] = R.rss_mb()
        if a.pack:
            res["pack"] = dict(fmt=a.pack, keep=a.keep, **{k: round(v, 2) if isinstance(v, float) else v
                                                           for k, v in m.pstat.items()},
                               outlier_cols={k: v for k, v in m.cols.items() if v})
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(a.out + ".tmp", a.out)
        with gzip.open(a.out[:-5] + ".sha256.json.gz", "wt") as f:
            json.dump(m.hub.sha, f)
        if m.router_logits:                                   # router logits + bias of every MoE layer / position
            ks = sorted(m.router_logits)
            np.savez_compressed(a.out[:-5] + ".router.npz", keys=np.array(ks, np.int32),
                                logits=np.stack([m.router_logits[k][0] for k in ks]),
                                ids=np.stack([m.router_logits[k][1] for k in ks]),
                                w=np.stack([m.router_logits[k][2] for k in ks]),
                                bias=np.stack([m.router_bias[l] for l in sorted(m.router_bias)]),
                                bias_layers=np.array(sorted(m.router_bias), np.int32))
        if m.mla_cap:
            ks = sorted(m.mla_cap)
            np.savez_compressed(a.out[:-5] + ".mla.npz", keys=np.array(ks, np.int32),
                                **{f"{f}_{l}_{p}": m.mla_cap[(l, p)][f] for (l, p) in ks for f in m.mla_cap[(l, p)]})

    if a.prefill_only:                                        # logits of every prompt position in one forward
        t0 = time.time()
        lg = m.forward(ids, logits_rows=list(range(len(ids))))
        res["prefill_logits_top10"] = [top(x, tok) for x in lg]
        res["prefill_argmax"] = [int(np.argmax(x)) for x in lg]
        res["prefill_seconds"] = round(time.time() - t0, 1)
        np.save(a.out[:-5] + ".logits.npy", lg.astype(np.float32))
        res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save()
        return
    gen = []
    feed = ids
    first = 0
    if a.resume and os.path.exists(a.checkpoint + ".json"):
        mj = m.load_state(a.checkpoint)
        if mj.get("prompt_ids") != ids:
            raise SystemExit("--resume: checkpoint belongs to another prompt")
        gen = list(mj["generated_ids"])
        if os.path.exists(a.out):
            old = json.load(open(a.out))
            res["steps"] = old.get("steps", [])[:len(gen)]
            res["started"] = old.get("started", res["started"])
        res["resumed"] = res.get("resumed", []) + [dict(at=time.strftime("%Y-%m-%d %H:%M:%S"), pos=m.pos, tokens=len(gen))]
        feed, first = [gen[-1]], len(gen)
        print(f"resumed at pos {m.pos} after {len(gen)} generated tokens", flush=True)
    for s in range(first, a.new):
        t0 = time.time()
        lg = m.forward(feed)[-1]
        nxt = int(np.argmax(lg))
        gen.append(nxt)
        np.save(a.out[:-5] + f".step{s}.logits.npy", lg.astype(np.float32))
        res["steps"].append(dict(step=s, fed=feed, pos_after=m.pos, next_id=nxt, next_text=tok.decode([nxt]),
                                 seconds=round(time.time() - t0, 1), finite=bool(np.isfinite(lg).all()),
                                 top10=top(lg, tok)))
        res["generated_ids"] = gen
        res["text"] = a.prompt + tok.decode(gen)
        print(f"step {s}: {nxt} {tok.decode([nxt])!r}  ({time.time() - t0:.0f} s)  text={res['text']!r}", flush=True)
        save()
        if a.checkpoint:
            m.save_state(a.checkpoint, meta=dict(prompt_ids=ids, generated_ids=gen))
        feed = [nxt]
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()


if __name__ == "__main__":
    main()
