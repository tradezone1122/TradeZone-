#!/usr/bin/env python3
"""VOID ZERO — LM head modes on OLMoE (phase 8 part E).

    python3 tools/vz_head_bench.py --vzm olmoe-q4.vzm --segments a.npy ... --hot 2048 4096 8192 --topk 1 40 \
        --out results/phase8/step5/head.json

Teacher-forced decode (prefill 32, 96 single steps) per segment, model in stream mode with every dense layer
and all experts resident (so only the LM head differs between runs). Modes: 0 resident head (reference),
1 streamed head, 2 exact top-K with H hot rows (hot = the H most frequent tokens in the calibration texts of
all domains, disjoint from the evaluation texts). Checked per step against mode 0: identical logits (mode 1),
identical top-K indices AND values (mode 2). Measured: head rows computed/token, head bytes read/token,
tokens/s, memory of the head structures. Also "approximate mode" (hot rows only, no bound check): how often
its argmax differs from the exact argmax.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_lib  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--vzm", required=True); ap.add_argument("--segments", nargs="+", required=True)
ap.add_argument("--hot", type=int, nargs="+", default=[2048, 4096, 8192]); ap.add_argument("--topk", type=int, nargs="+", default=[1, 40])
ap.add_argument("--data", default="/home/user/models/data"); ap.add_argument("--out", required=True)
a = ap.parse_args()
counts = np.zeros(50304, np.int64)
for d in ("en_wiki", "ar_wiki", "code", "chat"):
    counts += np.bincount(np.load(os.path.join(a.data, f"olmoe_{d}_calib.npy")), minlength=50304)
counts += np.bincount(np.load(os.path.join(a.data, "olmoe_calib.npy")), minlength=50304)
order = np.argsort(-counts, kind="stable")


def run(mode, hot=(), k=1):
    m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_STREAM, max_seq=140, io_threads=4, ring=3, lazy=True)
    L, E = m.h.n_layers, m.h.n_experts
    m.set_plan([1] * L, [E] * L, True)
    mem0 = m.stats()["mem_global_bytes"]
    if mode:
        m.set_head_mode(mode, hot, k)
    mem1 = m.stats()["mem_global_bytes"]
    outs, dt, n = [], 0.0, 0
    for f in a.segments:
        ids = np.load(f)[:129].tolist()
        m.forward(ids[:32], 0)
        h0 = m.head_stats()
        t0 = time.perf_counter()
        for i in range(96):
            outs.append(m.forward([ids[32 + i]], 32 + i))
        dt += time.perf_counter() - t0
        n += 96
    hs = m.head_stats()
    m.close()
    return np.array(outs), dict(tok_s=n / dt, head_rows_per_token=hs["rows_computed"] / max(hs["calls"], 1),
                                head_bytes_per_token=hs["bytes_read"] / max(hs["calls"], 1),
                                global_mem_before_mb=mem0 / 2**20, global_mem_after_mb=mem1 / 2**20)


ref, r0 = run(0)
res = dict(reference=r0, runs=[])
print("mode0", r0)
o1, r1 = run(1)
r1["bit_identical_steps"] = int(sum(np.array_equal(x, y) for x, y in zip(o1, ref)))
res["runs"].append(dict(mode=1, **r1)); print("mode1", r1)
for H in a.hot:
    hot = order[:H].tolist()
    hs = set(hot)
    approx_ok = float(np.mean([int(np.argmax(r)) in hs for r in ref]))   # approx mode = argmax restricted to hot rows
    for k in a.topk:
        o, r = run(2, hot, k)
        ok_idx = ok_val = 0
        for x, y in zip(ref, o):
            tx, ty = np.argsort(-x, kind="stable")[:k], np.argsort(-y, kind="stable")[:k]
            ok_idx += np.array_equal(tx, ty); ok_val += np.array_equal(x[tx], y[ty])
        r.update(hot=H, topk=k, steps=len(ref), topk_indices_identical=int(ok_idx), topk_values_identical=int(ok_val),
                 approx_hot_only_argmax_correct=approx_ok, rows_fraction=r["head_rows_per_token"] / 50304)
        res["runs"].append(dict(mode=2, **r)); print("mode2", {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items()}, flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
json.dump(res, open(a.out, "w"), indent=1)
