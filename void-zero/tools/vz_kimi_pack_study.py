#!/usr/bin/env python3
"""VOID ZERO — SPEED-B1 accuracy / bytes / time study of Q8G64 and Q4G64 on REAL Kimi K3.1 dense matrices with REAL
captured activations (results/kimi_k31/capture_paris.npz, prompt "The capital of France is Paris.", 8 tokens).

Matrices (layers 0 and 1, streamed from the hub) and their real inputs:
  layer 0 / 1 KDA projections q, k, v, g, f_a, b : the attention input kda<l>.x;  f_b : x @ f_a^T (exact);
  o_proj : kda<l>.o_normed;  layer 0 dense MLP gate / up : attnres1.out (pre-FFN AttnRes output of layer 0);
  down : situ(gate, up) (exact);  layer 1 MoE router, latent down projection, shared experts gate / up : attnres3.out;
  shared down : situ(gate, up) (exact).
Per matrix: bytes BF16 vs packed, weight error, output error  ||y - y_ref|| / ||y_ref||  with y_ref = x @ W_bf16^T in
float64, both for the VOID kernel (vz_matmul: int8 activations) and for the packed weights alone (float64), the router
top-16 agreement, quantisation and matmul times.  Label: CPU (real weights, real activations).
    python3 tools/vz_kimi_pack_study.py --out results/kimi_k31/pack_study.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vz_kimi_pack as KP  # noqa: E402
import vz_kimi_real as R  # noqa: E402
from vz_kimi_real import PFX  # noqa: E402

CAP = os.path.join(os.path.dirname(HERE), "results", "kimi_k31", "capture_paris.npz")


def f64(w):
    return R.bf16(w).astype(np.float64)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", type=int, default=0, help="outlier split: keep up to K calibrated input channels exact")
    a = ap.parse_args()
    z = np.load(CAP)
    m = R.KimiReal()
    situ = lambda g, u: m.situ(g.astype(np.float32), u.astype(np.float32)).astype(np.float64)  # noqa: E731
    rows, t0 = [], time.time()
    tf = time.time()
    W = {}
    for l in (0, 1):
        W.update(m.fetch(m.layer_names(l)))
    fetch_s = time.time() - tf
    jobs = []
    for l in (0, 1):
        at = f"{PFX}layers.{l}.self_attn."
        x = z[f"kda{l}.x"].astype(np.float64)
        for n in ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj"):
            jobs.append((f"L{l}.attn.{n}", at + n + ".weight", x))
        jobs.append((f"L{l}.attn.f_b_proj", at + "f_b_proj.weight", x @ f64(W[at + "f_a_proj.weight"]).T))
        jobs.append((f"L{l}.attn.o_proj", at + "o_proj.weight", z[f"kda{l}.o_normed"].astype(np.float64)))
    p0 = f"{PFX}layers.0.mlp."
    h0 = z["attnres1.out"].astype(np.float64)
    for n in ("gate_proj", "up_proj"):
        jobs.append((f"L0.mlp.{n}", p0 + n + ".weight", h0))
    jobs.append(("L0.mlp.down_proj", p0 + "down_proj.weight",
                 situ(h0 @ f64(W[p0 + "gate_proj.weight"]).T, h0 @ f64(W[p0 + "up_proj.weight"]).T)))
    p1 = f"{PFX}layers.1.block_sparse_moe."
    h1 = z["attnres3.out"].astype(np.float64)
    jobs.append(("L1.moe.router", p1 + "gate.weight", h1))
    jobs.append(("L1.moe.latent_down", p1 + "routed_expert_down_proj.weight", h1))
    for n in ("gate_proj", "up_proj"):
        jobs.append((f"L1.moe.shared.{n}", p1 + f"shared_experts.{n}.weight", h1))
    jobs.append(("L1.moe.shared.down_proj", p1 + "shared_experts.down_proj.weight",
                 situ(h1 @ f64(W[p1 + "shared_experts.gate_proj.weight"]).T, h1 @ f64(W[p1 + "shared_experts.up_proj.weight"]).T)))
    bias = np.asarray(W[p1 + "gate.e_score_correction_bias"], np.float64)
    for tag, name, x in jobs:
        w = W[name]
        wf = f64(w)
        y_ref = x @ wf.T
        t = time.time()
        R.KimiReal.mm(x.astype(np.float32), w)
        t_np = time.time() - t
        r = dict(matrix=tag, tensor=name, shape=list(w.shape), bf16_bytes=int(w.nbytes), numpy_bf16_mm_s=round(t_np, 4))
        cal, ev = slice(0, 4), slice(4, None)             # calibrate on tokens 0-3, evaluate on tokens 4-7
        cols = KP.outlier_channels(x[cal], a.keep) if a.keep else []
        r["keep_cols"] = cols
        x, y_ref = (x[ev], y_ref[ev]) if a.keep else (x, y_ref)
        variants = [(f, cols) for f in ("q8", "q4")] + ([(f + "_nokeep", []) for f in ("q8", "q4")] if a.keep else [])
        for key, kc in variants:
            fmt = key[:2]
            t = time.time()
            p = KP.Packed(w, fmt, kc)
            tq = time.time() - t
            d = p.dequant().astype(np.float64)
            y_w = x @ d.T
            x32 = x.astype(np.float32)
            p(x32)
            t = time.time()
            y_k = p(x32).astype(np.float64)
            tk = time.time() - t
            r[key] = dict(bytes=int(p.nbytes), rel_weight=round(p.rel_w, 6), rel_out_weights_only=round(rel(y_w, y_ref), 6),
                          rel_out_void_kernel=round(rel(y_k, y_ref), 6), quant_s=round(tq, 3), kernel_mm_s=round(tk, 5))
            if tag == "L1.moe.router" and not a.keep:
                def top(lg):
                    s = 1.0 / (1.0 + np.exp(-lg)) + bias
                    return [set(np.argsort(-row)[:16].tolist()) for row in s]
                ref_sel, k_sel = top(y_ref), top(y_k)
                r[key]["router_top16_overlap"] = [len(u & v) for u, v in zip(ref_sel, k_sel)]
        rows.append(r)
        print(json.dumps({k: r[k] for k in ("matrix",)} | {f: {kk: r[f][kk] for kk in ("rel_weight", "rel_out_void_kernel")}
                                                           for f in ("q8", "q4")}), flush=True)
    tot = {f: sum(r[f]["bytes"] for r in rows) for f in ("q8", "q4")}
    tot["bf16"] = sum(r["bf16_bytes"] for r in rows)
    out = dict(label="CPU (real Kimi K3.1 weights of layers 0-1, real captured activations): Q8G64 / Q4G64 packing of "
                     "dense BF16 matrices; errors vs float64 with the BF16 weights"
                     + (f"; outlier split: <= {a.keep} input channels kept exact, calibrated on tokens 0-3, errors on tokens 4-7"
                        if a.keep else ""), keep=a.keep, rows=rows, bytes=tot,
               fetch_s=round(fetch_s, 1), seconds=round(time.time() - t0, 1), peak_rss_mb=R.rss_mb())
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(dict(bytes=tot, seconds=out["seconds"])))


if __name__ == "__main__":
    main()
