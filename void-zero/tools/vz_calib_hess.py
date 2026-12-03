#!/usr/bin/env python3
"""S7: second-order input statistics for error-feedback (GPTQ-style) 4-bit quantisation.

Like tools/vz_calib_awq.py (same engine dump points, same CALIBRATION files — never an evaluation file), but it
accumulates the full input Gram matrix H = sum_t x_t x_t^T per quantised-matrix input instead of its diagonal:
    blk.l.attn_in  [d][d]    -> wq, wk, wv
    blk.l.wo_in    [qd][qd]  -> wo
    blk.l.ffn_in   [d][d]    -> every expert's w_gate / w_up of layer l (the union of the rows routed to the experts;
                                per-expert Gram matrices would need 64 x 16 x 32 MB — see docs/S7_QUANTIZATION.md)
    blk.l.exph     [ff][ff]  -> every expert's w_down of layer l (pooled over the experts' h rows)
    head_in        [d][d]    -> lm_head (kept Q8 by default; collected for completeness)
Also keeps the per-expert diagonal (mean squares) so the group scale/min fit can stay expert-specific.

    python3 tools/vz_calib_hess.py --vzm /home/user/models/vzm/olmoe-1b-7b-q8.vzm --out /home/user/models/calib/hess_olmoe.npz
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_lib  # noqa: E402

DD = "/home/user/models/data/"
CALIB = ["olmoe_en_wiki_calib.npy", "olmoe_code_calib.npy", "olmoe_ar_wiki_calib.npy", "olmoe_chat_calib.npy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vzm", required=True)
    ap.add_argument("--calib", nargs="+", default=CALIB)
    ap.add_argument("--tokens-per-file", type=int, default=512)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if any("eval" in f or "ppl" in f for f in a.calib):
        sys.exit("refused: calibration must not use evaluation files")
    m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_RAM, max_seq=a.window + 8)
    m.set_expert_parallel(False)
    h = m.h
    d, qd = h.d_model, h.n_heads * h.head_dim
    ff = h.exp_ff if h.n_experts else h.d_ff
    gram, cnt, diag, dcnt = {}, {}, {}, {}

    def add_g(key, x):
        if key not in gram:
            gram[key] = np.zeros((x.shape[1], x.shape[1]))
            cnt[key] = 0
        gram[key] += x.T @ x
        cnt[key] += x.shape[0]

    def add_d(key, x):
        diag[key] = diag.get(key, 0) + np.einsum("ij,ij->j", x, x)
        dcnt[key] = dcnt.get(key, 0) + x.shape[0]

    def cb(name, layer, data, n, user):
        nm = name.decode()
        cols = {"attn_norm": d, "attn_ctx": qd, "ffn_in": d, "mlp_h": ff, "exp_x": d, "exp_h": ff, "final_norm": d}.get(nm)
        if cols is None:
            return
        x = np.ctypeslib.as_array(data, shape=(n,)).reshape(-1, cols).astype(np.float64)
        if nm == "attn_norm":
            add_g(f"blk.{layer}.attn_in", x)
        elif nm == "attn_ctx":
            add_g(f"blk.{layer}.wo_in", x)
        elif nm == "ffn_in":
            add_g(f"blk.{layer}.ffn_in", x)
        elif nm == "mlp_h":
            add_g(f"blk.{layer}.down_in", x)
        elif nm == "exp_x":
            add_d(f"blk.{layer // 1024}.exp.{layer % 1024}.x", x)
        elif nm == "exp_h":
            add_g(f"blk.{layer // 1024}.exph", x)
            add_d(f"blk.{layer // 1024}.exp.{layer % 1024}.h", x)
        elif nm == "final_norm":
            add_g("head_in", x)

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
    for k, g in gram.items():
        out[k + "|H"] = (g / cnt[k]).astype(np.float32)
        out[k + "|n"] = np.array(cnt[k])
    for k, s in diag.items():
        out[k + "|ms"] = (s / dcnt[k]).astype(np.float32)
        out[k + "|n"] = np.array(dcnt[k])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **out)
    print(f"{len(gram)} Gram matrices, {len(diag)} diagonals from {ntok} calibration tokens -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
