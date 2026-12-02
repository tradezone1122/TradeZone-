#!/usr/bin/env python3
"""Offline study: can an EXACT top-K LM head skip most rows with a low-rank sketch bound?

For an orthonormal basis U (top-r right singular vectors of the dequantised head W, V x d):
   logit_v = w_v . x = (U^T w_v).(U^T x) + w_v_perp . x_perp  <=  sketch_v + ||w_v_perp|| * ||x_perp||
and >= sketch_v - ||w_v_perp|| ||x_perp||. Rows whose UPPER bound is below the K-th largest LOWER bound can
never be in the top-K -> skipped exactly. x is the activation the kernel really uses (int8 per 64-group,
dequantised). Reports the fraction of rows that would still need an exact computation, per rank r and K,
on the teacher-forced evaluation tokens of three domains.
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_import, vz_lib  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--vzm", required=True); ap.add_argument("--segments", nargs="+", required=True)
ap.add_argument("--ranks", type=int, nargs="+", default=[64, 128, 256, 512]); ap.add_argument("--out", required=True)
a = ap.parse_args()
meta, ents = vz_import.read_vzm(a.vzm)
e = next(x for x in ents if x["name"] == "lm_head")
mm = np.memmap(a.vzm, dtype=np.uint8, mode="r")
W = vz_import.dequant(bytes(mm[e["offset"]:e["offset"] + e["nbytes"]]), e["dtype"], e["shape"]).astype(np.float32)
m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_RAM, max_seq=140)
X = []
for f in a.segments:
    ids = np.load(f)[:129].tolist()
    cap = {}
    m.capture(cap)
    m.forward(ids[:32], 0)
    for i in range(96):
        cap.clear()
        m.forward([ids[32 + i]], 32 + i)
        X.append(cap[("final_norm", -1)].copy())
    m.capture(None)
m.close()
X = np.array(X)
# activation as the kernel sees it (int8 per 64-group)
G = X.reshape(len(X), -1, 64)
sx = np.abs(G).max(2, keepdims=True) / 127.0
Xh = (np.rint(G / np.where(sx > 0, sx, 1)) * sx).reshape(X.shape).astype(np.float64)
C = W.T.astype(np.float64) @ W.astype(np.float64)
evals, evecs = np.linalg.eigh(C)
U_all = evecs[:, ::-1]
exact = Xh @ W.T.astype(np.float64)
res = dict(tokens=len(X), vocab=W.shape[0], d=W.shape[1], results=[])
for r in a.ranks:
    U = U_all[:, :r]
    Ws = W.astype(np.float64) @ U                     # V x r sketch
    wperp = np.sqrt(np.maximum((W.astype(np.float64) ** 2).sum(1) - (Ws ** 2).sum(1), 0))
    for K in (1, 40):
        frac = []
        for t in range(len(X)):
            xs = U.T @ Xh[t]
            xperp = np.sqrt(max(Xh[t] @ Xh[t] - xs @ xs, 0))
            sk = Ws @ xs
            lo, hi = sk - wperp * xperp, sk + wperp * xperp
            tau = np.partition(lo, -K)[-K]
            need = hi >= tau
            assert set(np.argsort(-exact[t])[:K]) <= set(np.nonzero(need)[0])     # exactness of the bound
            frac.append(need.mean())
        res["results"].append(dict(rank=r, topk=K, rows_needed_mean=float(np.mean(frac)), rows_needed_p95=float(np.percentile(frac, 95)),
                                   sketch_mb_int8=W.shape[0] * r / 2**20, sketch_macs=W.shape[0] * r))
        print(f"rank {r:4d} K={K:2d}: rows needing exact compute mean {100 * np.mean(frac):.2f}% p95 {100 * np.percentile(frac, 95):.2f}% "
              f"(sketch {W.shape[0] * r / 2**20:.1f} MB int8, {W.shape[0] * r / 1e6:.1f} M MAC vs {W.size / 1e6:.0f} M)", flush=True)
json.dump(res, open(a.out, "w"), indent=1)
