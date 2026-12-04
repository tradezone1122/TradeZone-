#!/usr/bin/env python3
"""VOID ZERO — capture REAL Kimi K3.1 intermediates of the first decoder layers for HDL replay (CPU, real weights).

Runs tools/vz_kimi_real.py KimiReal on the prompt for layers 0 .. N-1 (stop_after) with instrumented copies of the
layer functions (same C kernels, same order; the instrumented result is checked against the original method run on a
copy of the state) and saves, per KDA layer: the attention input, raw q/k/v projections, conv weights, conv output,
q / k after L2 norm (+ q scale), gate input, A_log, dt_bias, gate g, beta, delta-rule output o, output gate input,
o_norm weight, gated-RMSNorm output; for layer 0 (dense FFN) the SiTU inputs / output; for the first MoE layer the
latent activation, routing, the weights of the first selected experts (checkpoint MXFP4 bytes) and their outputs.
Also the pre-attention AttnRes call of layer 1 (inputs, weights, output).
    python3 tools/vz_kimi_capture.py --layers 2 --out results/kimi_k31/capture_paris.npz
Label: CPU (real weights). These are the reference values the HDL replays compare against.
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vz_kimi_real as R  # noqa: E402
from vz_kimi_real import LIB, P, chk, PFX, MX  # noqa: E402

NEXP = 2


class Cap(R.KimiReal):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.cap = {}

    def kda(self, l, x, W):
        # reference: the original method on a copy of this layer's state
        conv0, S0 = self.conv[l].copy(), self.S[l].copy()
        ref = super().kda(l, x, W)
        conv_after, S_after = self.conv[l].copy(), self.S[l].copy()
        self.conv[l], self.S[l] = conv0, S0
        a = f"{PFX}layers.{l}.self_attn."
        T, H, D = x.shape[0], self.kH, self.kD
        pk = H * D
        c = {}
        c["x"] = x.copy()
        c["conv_state_in"] = conv0.copy()
        c["S_in"] = S0.copy()
        qkv = np.ascontiguousarray(np.concatenate([self.mm(x, W[a + "q_proj.weight"]), self.mm(x, W[a + "k_proj.weight"]),
                                                   self.mm(x, W[a + "v_proj.weight"])], 1))
        cw = np.ascontiguousarray(np.concatenate([W[a + f"{z}_conv1d.weight"].reshape(pk, self.kW) for z in "qkv"], 0))
        c["qkv"], c["conv_w"] = qkv.copy(), cw.copy()
        y = np.empty_like(qkv)
        chk(LIB.vz_k_conv(T, 3 * pk, self.kW, P(qkv), P(cw), P(self.conv[l]), P(y)), "conv")
        c["conv_out"] = y.copy()
        q, k, v = (np.ascontiguousarray(y[:, i * pk:(i + 1) * pk]) for i in range(3))
        chk(LIB.vz_k_l2norm(T, H, D, P(q), 1e-6), "l2q")
        chk(LIB.vz_k_l2norm(T, H, D, P(k), 1e-6), "l2k")
        q *= np.float32(D ** -0.5)
        c["q"], c["k"], c["v"] = q.copy(), k.copy(), v.copy()
        gin = np.ascontiguousarray(self.mm(self.mm(x, W[a + "f_a_proj.weight"]), W[a + "f_b_proj.weight"]))
        g = np.empty_like(gin)
        A_log = np.ascontiguousarray(W[a + "A_log"].reshape(-1)[:H])
        dtb = np.ascontiguousarray(W[a + "dt_bias"])
        chk(LIB.vz_k_gate(T, H, D, P(gin), P(A_log), P(dtb), self.lb, P(g)), "gate")
        c["gin"], c["A_log"], c["dt_bias"], c["g"] = gin.copy(), A_log.copy(), dtb.reshape(-1).copy(), g.copy()
        blog = np.ascontiguousarray(self.mm(x, W[a + "b_proj.weight"]), np.float32)
        beta = np.ascontiguousarray(1.0 / (1.0 + np.exp(-blog)), np.float32)
        c["beta_logit"], c["beta"] = blog.copy(), beta.copy()
        o = np.empty((T, pk), np.float32)
        chk(LIB.vz_linattn(H, D, D, 1, P(self.S[l]), P(q), P(k), P(v), P(g), P(beta), T, P(o)), "linattn")
        c["o"], c["S_out"] = o.copy(), self.S[l].copy()
        og = np.ascontiguousarray(self.mm(x, W[a + "g_proj.weight"]))
        nw = np.ascontiguousarray(W[a + "o_norm.weight"])
        on = np.empty_like(o)
        chk(LIB.vz_k_rmsnorm_gated(T, H, D, P(o), P(og), P(nw), self.eps, P(on)), "o_norm")
        c["og"], c["o_norm_w"], c["o_normed"] = og.copy(), nw.copy(), on.copy()
        out = self.mm(on, W[a + "o_proj.weight"])
        c["out"] = out.copy()
        c["matches_original"] = np.array([np.array_equal(out, ref) and np.array_equal(self.S[l], S_after)
                                          and np.array_equal(self.conv[l], conv_after)])
        assert c["matches_original"][0], "instrumented KDA != KimiReal.kda"
        self.cap[f"kda{l}"] = c
        return out

    def attn_res(self, prefix, delta, blocks, nblk, widx, nw, qw, ow, oeps):
        pre = (prefix.copy(), None if delta is None else delta.copy(), blocks.copy())
        out = super().attn_res(prefix, delta, blocks, nblk, widx, nw, qw, ow, oeps)
        n = sum(1 for k in self.cap if k.startswith("attnres"))
        if n < 4:
            self.cap[f"attnres{n}"] = dict(prefix=pre[0], delta=np.zeros(0, np.float32) if pre[1] is None else pre[1],
                                           blocks=pre[2], nblk=np.array([nblk]), widx=np.array([widx]), norm_w=nw.copy(),
                                           qk_w=qw.copy(), out_w=np.zeros(0, np.float32) if ow is None else ow.copy(),
                                           eps=np.array([self.eps, oeps], np.float32), out=out.copy())
        return out

    def situ(self, g, u):
        out = super().situ(g, u)
        if "situ" not in self.cap:
            self.cap["situ"] = dict(g=np.asarray(g, np.float32).copy(), u=np.asarray(u, np.float32).copy(), out=out.copy(),
                                    beta=np.array([self.beta, self.lbeta], np.float32))
        return out

    def ffn(self, l, x, W, st):
        out = super().ffn(l, x, W, st)
        if l == 0 or "moe" in self.cap:
            return out
        m = f"{PFX}layers.{l}.block_sparse_moe."
        r = self.routes[(l, self.pos)]
        ids = np.array(r["ids"], np.int32)
        lat = np.ascontiguousarray(self.mm(x, W[m + "routed_expert_down_proj.weight"]))
        exps = []
        for e in ids[0][:NEXP]:
            b = m + f"experts.{int(e)}."
            EW = self.fetch([b + f"{w}.weight_{z}" for w in ("w1", "w2", "w3") for z in ("packed", "scale")])
            h1 = MX(EW[b + "w1.weight_packed"], EW[b + "w1.weight_scale"])(lat)
            h3 = MX(EW[b + "w3.weight_packed"], EW[b + "w3.weight_scale"])(lat)
            s = R.KimiReal.situ(self, h1, h3)
            h = MX(EW[b + "w2.weight_packed"], EW[b + "w2.weight_scale"])(s)
            exps.append(dict(e=int(e), **{k.split(".")[-2] + "_" + k.split("_")[-1]: v for k, v in EW.items()},
                             h1=h1, h3=h3, s=s, h=h))
        self.cap["moe"] = dict(layer=np.array([l]), lat=lat, ids=ids, w=np.array(r["w"], np.float32),
                               routed_norm_w=np.ascontiguousarray(W[m + "routed_expert_norm.weight"]).copy(), experts=exps)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The capital of France is Paris.")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--ids-from", default=os.path.join(os.path.dirname(HERE), "results", "kimi_k31", "prefill_paris.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    src = json.load(open(a.ids_from))
    assert src["prompt"] == a.prompt
    ids = src["prompt_ids"]                                    # the token ids of the recorded whole-model run
    m = Cap(max_seq=len(ids) + 8)
    m.forward(ids, stop_after=a.layers)
    flat = dict(ids=np.array(ids, np.int32))
    for key, c in m.cap.items():
        for k, v in c.items():
            if k == "experts":
                for i, e in enumerate(v):
                    for kk, vv in e.items():
                        flat[f"{key}.e{i}.{kk}"] = np.asarray(vv)
            else:
                flat[f"{key}.{k}"] = np.asarray(v)
    np.savez_compressed(a.out, **flat)
    meta = dict(label="CPU (real Kimi K3.1 weights): captured intermediates for HDL replay", prompt_ids=ids,
                layers=a.layers, keys=sorted(flat), seconds=round(time.time() - t0, 1), peak_rss_mb=R.rss_mb(),
                trace=m.trace)
    json.dump(meta, open(a.out.replace(".npz", ".json"), "w"), indent=1, default=str)
    print(json.dumps({k: meta[k] for k in ("layers", "seconds", "peak_rss_mb")}))


if __name__ == "__main__":
    main()
