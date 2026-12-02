#!/usr/bin/env python3
"""VOID ZERO — computation vs data movement study on the REAL model (phase 8.1, step 5).

Measures, separately (never mixing "fewer bytes" with "fewer operations"):
  1 weight reuse across tokens (MoE prefill): experts selected by T consecutive tokens (real routing traces):
    weight BYTES read once per batch = unique experts x 3.54 MB; MACs unchanged (every token still multiplies
    its 8 experts). -> data movement only.
  2 activation sparsity inside the experts: h = silu(W_gate x) * (W_up x) computed with the dequantised real
    weights for the experts the router really chose. Exact zeros let W_down columns be skipped exactly
    (bytes AND MACs of W_down); near-zeros only approximately (error measured on the expert output).
  3 structured (block) sparsity: the same, with 64-column blocks of W_down (what a Q4G64 kernel could skip).
  4 operation counts per decoded token (from the model shapes): MACs and weight bytes per component.
Timing of the kernels (compute vs DRAM streaming, fusion, quantised GEMV) is in build/vz_compute_bench.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_import  # noqa: E402
import vz_lib  # noqa: E402


def rms(x, w, eps):
    return x / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + eps).astype(np.float32) * w


class _H:
    pass


def header_values(m):
    h = _H()
    for k in ("d_model", "n_layers", "exp_ff", "n_experts", "top_k", "vocab", "n_kv", "head_dim", "rms_eps", "norm_topk"):
        setattr(h, k, getattr(m.h, k))
    return h


def per_token(h, E, exp_bytes):
    d, L, ff, Ex, Kk = h.d_model, h.n_layers, h.exp_ff, h.n_experts, h.top_k
    comp = dict(
        attention_projections=dict(MACs=L * 4 * d * d, weight_bytes=L * 4 * E["blk.0.wq"]["nbytes"]),
        router=dict(MACs=L * Ex * d, weight_bytes=L * E["blk.0.router"]["nbytes"]),
        experts=dict(MACs=L * Kk * 3 * d * ff, weight_bytes=L * Kk * exp_bytes),
        lm_head=dict(MACs=h.vocab * d, weight_bytes=E["lm_head"]["nbytes"]),
        attention_scores_per_context_position=dict(MACs=L * 2 * h.n_kv * h.head_dim,
                                                   kv_bytes_f32=L * 2 * h.n_kv * h.head_dim * 4))
    tot_m = sum(v["MACs"] for k, v in comp.items() if not k.startswith("attention_scores"))
    tot_b = sum(v["weight_bytes"] for k, v in comp.items() if not k.startswith("attention_scores"))
    return dict(components=comp, total_MACs=tot_m, total_weight_bytes=tot_b, MAC_per_weight_byte=tot_m / tot_b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vzm", default="/home/user/models/vzm/olmoe-1b-7b-q4.vzm")
    ap.add_argument("--segments", nargs="+", required=True)
    ap.add_argument("--traces", nargs="+", required=True, help="routing traces .npz [tokens][layers][k]")
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 5, 10, 15])
    ap.add_argument("--tokens", type=int, default=24, help="decode tokens per segment for the sparsity study")
    ap.add_argument("--out", required=True)
    ap.add_argument("--recount", action="store_true", help="only recompute section 4 of an existing --out file")
    a = ap.parse_args()
    meta, ents = vz_import.read_vzm(a.vzm)
    E = {e["name"]: e for e in ents}
    mm = np.memmap(a.vzm, dtype=np.uint8, mode="r")

    def W(name):
        e = E[name]
        return vz_import.dequant(bytes(mm[e["offset"]:e["offset"] + e["nbytes"]]), e["dtype"], e["shape"]).astype(np.float32)

    exp_bytes = 3 * E["blk.0.exp.0.w_gate"]["nbytes"]
    if a.recount:
        m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_STREAM, max_seq=8, lazy=True)
        h = header_values(m)
        m.close()
        res = json.load(open(a.out))
        res["4_per_token_first_run_bug"] = "first run read the model header after close (all zeros); recomputed with --recount"
        res["4_per_token"] = per_token(h, E, exp_bytes)
        json.dump(res, open(a.out, "w"), indent=1)
        print(json.dumps(res["4_per_token"], indent=1))
        return
    res = dict(model=os.path.basename(a.vzm))
    # ------------------------------------------------------------- 1 weight reuse (prefill batching)
    exp_bytes = 3 * E["blk.0.exp.0.w_gate"]["nbytes"]
    reuse = []
    for f in a.traces:
        tr = np.load(f)["trace"]                                   # [N][L][K]
        N, L, K = tr.shape
        for T in (1, 2, 4, 8, 16, 32, 64, 128):
            if T > N:
                continue
            u = [len(np.unique(tr[s:s + T, l])) for s in range(0, N - T + 1, T) for l in range(L)]
            reuse.append(dict(trace=os.path.basename(f), T=T, unique_experts_per_layer=float(np.mean(u)),
                              weight_MB_per_token=float(np.mean(u)) * exp_bytes * L / T / 1e6,
                              reuse_factor=T * K / float(np.mean(u)), macs_per_token_change="none"))
    res["1_weight_reuse_prefill"] = reuse

    # ------------------------------------------------------------- 2/3 activation sparsity in experts
    m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_RAM, max_seq=256)
    h = header_values(m)                              # copied: the header pointer dies with the model
    eps = h.rms_eps
    recon = []
    Kk = h.top_k
    cache = {}
    stats = {l: dict(h_abs=[], err_exact=[], err={}, err_block={}) for l in a.layers}
    thr = (1e-3, 1e-2, 3e-2, 1e-1)
    keep = (0.5, 0.25, 0.1)
    for f in a.segments:
        ids = np.load(f)[: 32 + a.tokens].tolist()
        m.forward(ids[:32], 0)
        for i in range(a.tokens):
            cap = {}
            m.capture(cap)
            m.forward([ids[32 + i]], 32 + i)
            m.capture(None)
            for l in a.layers:
                prev = cap[("embed", -1)] if l == 0 else cap[("layer_out", l - 1)]
                mid = prev + cap[("attn_out", l)]
                if ("ffn_norm", l) not in cache:
                    cache[("ffn_norm", l)] = W(f"blk.{l}.ffn_norm")
                xn = rms(mid, cache[("ffn_norm", l)], eps)
                r = cap[("router", l)]
                sel = np.argsort(-r)[:Kk]
                pr = np.exp(r - r.max())
                pr /= pr.sum()
                wk = pr[sel] / (pr[sel].sum() if h.norm_topk else 1.0)
                ytot = np.zeros(h.d_model, np.float32)
                for e, we in zip(sel, wk):
                    key = (l, int(e))
                    if key not in cache:
                        cache[key] = (W(f"blk.{l}.exp.{e}.w_gate"), W(f"blk.{l}.exp.{e}.w_up"), W(f"blk.{l}.exp.{e}.w_down"))
                    Wg, Wu, Wd = cache[key]
                    g, u = Wg @ xn, Wu @ xn
                    hh = g / (1 + np.exp(-g)) * u
                    y = Wd @ hh
                    ytot += we * y
                    ny = np.linalg.norm(y) + 1e-30
                    st = stats[l]
                    rel = np.abs(hh) / (np.abs(hh).max() + 1e-30)
                    st["h_abs"].append([float((hh == 0).mean())] + [float((rel < t).mean()) for t in thr])
                    for t in thr:
                        z = np.where(rel < t, 0, hh)
                        st["err"].setdefault(t, []).append(float(np.linalg.norm(Wd @ z - y) / ny))
                    order = np.argsort(-np.abs(hh))
                    for kf in keep:
                        z = np.zeros_like(hh)
                        top = order[: int(kf * len(hh))]
                        z[top] = hh[top]
                        st["err"].setdefault(f"keep{kf}", []).append(float(np.linalg.norm(Wd @ z - y) / ny))
                        bl = np.abs(hh).reshape(-1, 64).sum(1)       # 64-column blocks (Q4G64 groups of W_down)
                        bk = np.argsort(-bl)[: max(1, int(kf * len(bl)))]
                        zb = np.zeros_like(hh).reshape(-1, 64)
                        zb[bk] = hh.reshape(-1, 64)[bk]
                        st["err_block"].setdefault(f"keep{kf}", []).append(float(np.linalg.norm(Wd @ zb.ravel() - y) / ny))
                mo = cap[("mlp_out", l)]
                recon.append(float(np.linalg.norm(ytot - mo) / (np.linalg.norm(mo) + 1e-30)))
            if len(cache) > 400:                              # bound memory: drop expert weights, keep norms
                cache = {k: v for k, v in cache.items() if k[0] == "ffn_norm"}
    m.close()
    sp = {}
    for l, st in stats.items():
        H = np.array(st["h_abs"])
        sp[l] = dict(samples=len(H), exact_zero_frac=float(H[:, 0].mean()),
                     frac_below={str(t): float(H[:, i + 1].mean()) for i, t in enumerate(thr)},
                     rel_err_zero_below={str(t): dict(mean=float(np.mean(v)), p95=float(np.percentile(v, 95)))
                                         for t, v in st["err"].items() if not isinstance(t, str)},
                     rel_err_keep_top_columns={k: dict(mean=float(np.mean(v)), p95=float(np.percentile(v, 95)))
                                               for k, v in st["err"].items() if isinstance(k, str)},
                     rel_err_keep_top_64col_blocks={k: dict(mean=float(np.mean(v)), p95=float(np.percentile(v, 95)))
                                                    for k, v in st["err_block"].items()})
    res["2_3_activation_sparsity"] = sp
    res["2_validation_numpy_vs_engine_mlp_out_rel_err"] = dict(mean=float(np.mean(recon)), max=float(np.max(recon)),
        note="float64/float32 numpy with dequantised weights vs the engine's int8-activation kernels")

    # ------------------------------------------------------------- 4 operations and bytes per decoded token
    res["4_per_token"] = per_token(h, E, exp_bytes)
    json.dump(res, open(a.out, "x"), indent=1)
    print(json.dumps(res["4_per_token"], indent=1))
    for l, v in sp.items():
        print(l, v["exact_zero_frac"], v["frac_below"], {k: round(x["mean"], 4) for k, x in v["rel_err_zero_below"].items()})


if __name__ == "__main__":
    main()
