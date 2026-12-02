#!/usr/bin/env python3
"""VOID ZERO — long context & KV cache quality/speed (phase 8 part F).

    python3 tools/vz_kv_bench.py --vzm olmoe-q4.vzm --contexts 128 512 1024 2048 4096 --out results/phase8/step6/kv.json

Model weights fully in RAM (to isolate the KV cache). For each context length C (first C tokens of a long
WikiText-2 passage) and each KV type (f32 exact, q8 int8+scale): chunked prefill (128 tokens per forward,
all logits) -> perplexity over the whole context, prefill speed, KV bytes; then 16 greedy decode steps ->
decode speed. For q8 the logits of every position are compared with f32 (max/mean abs error, relative error,
top-1 agreement) and the greedy continuations are compared.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_lib  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--vzm", required=True); ap.add_argument("--contexts", type=int, nargs="+", required=True)
ap.add_argument("--tokens", default="/home/user/models/data/olmoe_long_eval.npy"); ap.add_argument("--out", required=True)
a = ap.parse_args()
ids_all = np.load(a.tokens).tolist()
res = dict(file=os.path.basename(a.vzm), runs=[])
m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_RAM, max_seq=max(a.contexts) + 20)
for C in a.contexts:
    ids = ids_all[:C]
    per = {}
    for kv in (0, 1):
        m.set_kv(kv, 64)
        nll, logits_keep, t0 = 0.0, [], time.perf_counter()
        for c in range(0, C, 128):
            out = m.forward(ids[c:c + 128], c, all_logits=True)
            for i in range(out.shape[0]):
                p = c + i
                if p + 1 < C:
                    row = out[i].astype(np.float64); mx = row.max()
                    nll += float(np.log(np.exp(row - mx).sum()) + mx - row[ids[p + 1]])
            logits_keep.append(out[-8:].copy())               # last 8 positions of every chunk, for comparison
        pre = time.perf_counter() - t0
        kvb = m.stats()["kv_cache_bytes"]
        lg, pos, gen, t1 = out[-1], C, [], time.perf_counter()
        for _ in range(16):
            t = int(np.argmax(lg)); gen.append(t)
            lg = m.forward([t], pos); pos += 1
        dec = 16 / (time.perf_counter() - t1)
        per[kv] = dict(ppl=float(np.exp(nll / (C - 1))), prefill_tok_s=C / pre, decode_tok_s=dec, kv_bytes=kvb,
                       kv_bytes_per_token=kvb / C, greedy=gen, logits=np.concatenate(logits_keep))
    f, q = per[0], per[1]
    d = q["logits"].astype(np.float64) - f["logits"]
    r = dict(context=C, f32={k: v for k, v in f.items() if k != "logits"}, q8={k: v for k, v in q.items() if k != "logits"},
             q8_vs_f32=dict(max_abs=float(np.abs(d).max()), mean_abs=float(np.abs(d).mean()),
                            rel=float(np.linalg.norm(d) / np.linalg.norm(f["logits"])),
                            top1_agree=float((q["logits"].argmax(1) == f["logits"].argmax(1)).mean()),
                            ppl_delta_pct=100 * (q["ppl"] / f["ppl"] - 1),
                            greedy_identical=next((i for i, (x, y) in enumerate(zip(q["greedy"], f["greedy"])) if x != y), 16)))
    res["runs"].append(r)
    print(f"C={C}: f32 ppl={f['ppl']:.3f} KV={f['kv_bytes'] / 2**20:.0f}MB prefill={f['prefill_tok_s']:.1f} decode={f['decode_tok_s']:.2f} | "
          f"q8 ppl={q['ppl']:.3f} ({r['q8_vs_f32']['ppl_delta_pct']:+.2f}%) KV={q['kv_bytes'] / 2**20:.0f}MB decode={q['decode_tok_s']:.2f} "
          f"rel={r['q8_vs_f32']['rel']:.2e} top1={r['q8_vs_f32']['top1_agree']:.3f} greedy={r['q8_vs_f32']['greedy_identical']}/16", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
m.close()
