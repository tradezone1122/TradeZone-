#!/usr/bin/env python3
"""Activation statistics for activation-aware quantisation (phase 17).

Runs a VZM model (RAM mode, expert-parallel off so that every expert's inputs pass through the engine's dump points)
on calibration tokens and accumulates, for the INPUT of every quantised matrix, the mean square of each input column:
    blk.l.wq / wk / wv      <- attn_norm output (layer l)
    blk.l.wo                <- attention context before wo           ("attn_ctx")
    blk.l.w_gate / w_up     <- ffn_norm output (dense models)          ("ffn_in")
    blk.l.w_down            <- silu(gate)*up (dense)                    ("mlp_h")
    blk.l.exp.e.w_gate/up   <- the rows routed to expert e              ("exp_x")
    blk.l.exp.e.w_down      <- expert e's silu(gate)*up                 ("exp_h")
    lm_head                 <- final norm output                        ("final_norm")
The calibration tokens come from the *_calib.npy files (separate from every evaluation file).

    python3 tools/vz_calib_awq.py --vzm olmoe-1b-7b-q4.vzm --out results/phase17/awq_stats_olmoe.npz
"""
import argparse
import ctypes as C
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_lib  # noqa: E402

DD = "/home/user/models/data/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vzm", required=True)
    ap.add_argument("--calib", nargs="+", default=["olmoe_en_wiki_calib.npy", "olmoe_code_calib.npy",
                                                    "olmoe_ar_wiki_calib.npy", "olmoe_chat_calib.npy"])
    ap.add_argument("--tokens-per-file", type=int, default=512)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_RAM, max_seq=a.window + 8)
    m.set_expert_parallel(False)
    h = m.h
    acc = {}                                       # name -> [sum of squares (float64), count]

    def add(key, data, n, cols):
        x = np.ctypeslib.as_array(data, shape=(n,)).reshape(-1, cols).astype(np.float64)
        s = acc.get(key)
        if s is None:
            acc[key] = [np.einsum("ij,ij->j", x, x), x.shape[0]]
        else:
            s[0] += np.einsum("ij,ij->j", x, x)
            s[1] += x.shape[0]

    d, qd = h.d_model, h.n_heads * h.head_dim
    ff = h.exp_ff if h.n_experts else h.d_ff

    def cb(name, layer, data, n, user):
        nm = name.decode()
        if nm == "attn_norm":
            add(f"blk.{layer}.attn_in", data, n, d)
        elif nm == "attn_ctx":
            add(f"blk.{layer}.wo_in", data, n, qd)
        elif nm == "ffn_in":
            add(f"blk.{layer}.ffn_in", data, n, d)
        elif nm == "mlp_h":
            add(f"blk.{layer}.down_in", data, n, ff)
        elif nm == "exp_x":
            add(f"blk.{layer // 1024}.exp.{layer % 1024}.x", data, n, d)
        elif nm == "exp_h":
            add(f"blk.{layer // 1024}.exp.{layer % 1024}.h", data, n, ff)
        elif nm == "final_norm":
            add("head_in", data, n, d)

    fn = vz_lib.DUMP_FN(cb)
    m.L.vz_llm_set_dump(m.ptr, fn, None)
    t0, ntok = time.time(), 0
    for f in a.calib:
        ids = np.load(DD + f)[:a.tokens_per_file].tolist()
        for s in range(0, len(ids) - a.window + 1, a.window):
            m.forward(ids[s:s + a.window], 0, all_logits=True)
            ntok += a.window
        print(f"{f}: {ntok} tokens, {time.time() - t0:.0f}s", file=sys.stderr)
    m.L.vz_llm_set_dump(m.ptr, vz_lib.DUMP_FN(), None)
    m.close()
    out = {}
    for k, (ss, cnt) in acc.items():
        out[k + "|ms"] = (ss / cnt).astype(np.float32)
        out[k + "|n"] = np.array(cnt)
    np.savez(a.out, **out)
    print(f"{len(acc)} statistics from {ntok} tokens -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
