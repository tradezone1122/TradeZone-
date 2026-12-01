#!/usr/bin/env python3
"""VOID ZERO — offline study of expert predictors for prefetching (OLMoE).

    python3 tools/vz_prefetch_study.py --vzm olmoe-q4.vzm --calib-ids <data>/olmoe_calib.npy \
        --out results/phase7b/prefetch_study.json

Runs the model (RAM mode) over the calibration text: 64-token prefill + N greedy decode steps, and records
for every decoded token and layer the TRUE top-k experts (from the engine's router logits) and the
residual stream after each layer. Predictors for layer l2 = l + look, using only information available
when layer l has finished (the router of l2 has NOT been computed yet):
  freq       top-n most frequent experts of l2 (counted on the training half)
  prev       the experts l2 used for the previous token
  trans      sum over experts chosen at layer l of co-occurrence counts (l -> l2, training half)
  pregate    router of l2 applied to RMSNorm(residual after layer l) with l2's ffn_norm weights
Tokens are split in half: statistics from the first half, evaluation on the second half.
Metrics per predictor and n: recall = |pred ∩ true| / k (prediction accuracy), precision,
wasted bytes/token = predicted-but-unused experts x expert bytes (summed over layers), and the fraction
of the cache MISSES (engine's LRU simulated at the given slots/layer) that the prediction would cover.
Also writes the transition / frequency tables used by the engine's table-based runtime prefetch.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_import  # noqa: E402
import vz_lib  # noqa: E402
from vz_planner import simulate_layer  # noqa: E402


def topn(score, n):
    return np.argsort(-score, kind="stable")[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vzm", required=True)
    ap.add_argument("--calib-ids", required=True)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--slots", type=int, nargs="+", default=[8, 12, 16])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_RAM, max_seq=64 + a.gen + 4)
    L, E, K, d = m.h.n_layers, m.h.n_experts, m.h.top_k, m.h.d_model
    eps = m.h.rms_eps
    ids = np.load(a.calib_ids)[:64]
    cap = {}
    m.capture(cap)
    lg = m.forward(ids, 0)
    pos, sel, hid = len(ids), [], []
    for _ in range(a.gen):
        cap.clear()
        t = int(np.argmax(lg))
        lg = m.forward([t], pos)
        pos += 1
        sel.append([np.sort(np.argsort(-cap[("router", l)])[:K]) for l in range(L)])
        hid.append([cap[("layer_out", l)].copy() for l in range(L)])
    m.capture(None)
    m.close()
    sel = np.array(sel)             # [T][L][K]
    hid = np.array(hid)             # [T][L][d]
    T = len(sel)

    meta, ents = vz_import.read_vzm(a.vzm)
    mm = np.memmap(a.vzm, dtype=np.uint8, mode="r")
    ent = {e["name"]: e for e in ents}

    def f32(name, shape):
        e = ent[name]
        return np.frombuffer(bytes(mm[e["offset"]:e["offset"] + int(np.prod(shape)) * 4]), dtype="<f4").reshape(shape)
    router = [f32(f"blk.{l}.router", (E, d)) for l in range(L)]
    fnorm = [f32(f"blk.{l}.ffn_norm", (d,)) for l in range(L)]
    exp_bytes = ent["blk.0.exp.0.w_down"]["offset"] + ent["blk.0.exp.0.w_down"]["nbytes"] - ent["blk.0.exp.0.w_gate"]["offset"]

    half = T // 2
    tr, te = range(half), range(half, T)
    freq = np.zeros((L, E))
    trans = np.zeros((L, E, E))               # trans[l][j][e]: j chosen at l, e chosen at l+1 (same token)
    for t in tr:
        for l in range(L):
            freq[l, sel[t, l]] += 1
            if l + 1 < L:
                for j in sel[t, l]:
                    trans[l, j, sel[t, l + 1]] += 1

    def predict(kind, t, l, l2, n):
        if kind == "freq":
            return topn(freq[l2], n)
        if kind == "prev":
            return sel[t - 1, l2][:n] if t > 0 else topn(freq[l2], n)
        if kind == "trans":
            return topn(trans[l, sel[t, l]].sum(0) + 1e-6 * freq[l2], n)
        if kind == "pregate":
            x = hid[t, l].astype(np.float64)
            xn = x / np.sqrt((x * x).mean() + eps) * fnorm[l2]
            return topn(router[l2] @ xn, n)
        raise ValueError(kind)

    # misses of the engine's cache policy on the evaluation half (per slots/layer)
    miss_sets = {}
    for s in a.slots:
        ms = []
        for l in range(L):
            per_tok = []
            # replay to know WHICH experts miss: re-simulate with membership tracking
            from collections import OrderedDict
            cache = OrderedDict()
            for t in range(T):
                needed = sorted(int(x) for x in sel[t, l])
                missed = set()
                for c0 in range(0, len(needed), s):
                    chunk, cs = needed[c0:c0 + s], set(needed[c0:c0 + s])
                    for e in chunk:
                        if e in cache:
                            cache.move_to_end(e)
                            continue
                        missed.add(e)
                        if len(cache) >= s:
                            del cache[next(k for k in cache if k not in cs)]
                        cache[e] = None
                per_tok.append(missed)
            ms.append(per_tok)
        miss_sets[s] = ms

    results = []
    for look in (1, 2):
        for kind in ("freq", "prev", "trans", "pregate"):
            if kind == "trans" and look != 1:
                continue
            for n in (8, 12, 16):
                rec, prec, waste, cov = [], [], 0.0, {s: [0, 0] for s in a.slots}
                for t in te:
                    for l in range(L - look):
                        l2 = l + look
                        p = set(int(x) for x in predict(kind, t, l, l2, n))
                        true = set(int(x) for x in sel[t, l2])
                        h = len(p & true)
                        rec.append(h / K)
                        prec.append(h / n)
                        waste += (n - h) * exp_bytes
                        for s in a.slots:
                            mset = miss_sets[s][l2][t]
                            cov[s][0] += len(mset & p)
                            cov[s][1] += len(mset)
                results.append(dict(predictor=kind, lookahead=look, n=n, recall=float(np.mean(rec)),
                                    precision=float(np.mean(prec)),
                                    wasted_bytes_per_token=waste / len(te),
                                    miss_coverage={str(s): (c[0] / c[1] if c[1] else None) for s, c in cov.items()}))
                r = results[-1]
                print(f"look={look} {kind:<8} n={n:2d} recall={r['recall']:.3f} precision={r['precision']:.3f} "
                      f"waste={r['wasted_bytes_per_token'] / 1e6:6.1f}MB/tok miss-coverage " +
                      " ".join(f"s{s}={v:.3f}" for s, v in r["miss_coverage"].items() if v is not None))
    tables = os.path.splitext(a.out)[0]
    np.save(tables + ".trans.npy", (trans / np.maximum(trans.sum(2, keepdims=True), 1)).astype(np.float32))
    np.save(tables + ".freq.npy", np.repeat(freq[np.r_[1:L, 0]][:, None, :], E, axis=1).astype(np.float32))
    json.dump(dict(tokens=T, train_tokens=half, test_tokens=T - half, expert_bytes=int(exp_bytes),
                   results=results), open(a.out, "w"), indent=1)
    print(f"[study] wrote {a.out}")


if __name__ == "__main__":
    main()
