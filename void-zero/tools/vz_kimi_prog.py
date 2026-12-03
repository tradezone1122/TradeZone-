#!/usr/bin/env python3
"""VOID ZERO — complete Kimi K3.1 execution program on a TINY random-weight model with the Kimi K3.1 STRUCTURE.

This is NOT Kimi: the weights are random and the sizes are tiny. It executes, end to end, every operation a Kimi K3.1
decoder needs, in the order vLLM's KimiDecoderLayer / KimiModel uses them (vLLM commit 9ec9eff2, see src/vz_kimi.c):
  embedding -> per layer:  AttnRes (pre-attention, block write every `blk` layers) -> attention
                           (KDA layers: q/k/v projections -> short causal conv + SiLU (rolling state) -> q/k L2 norm,
                            q * hd^-0.5 -> KDA gate (lower bound) -> beta = sigmoid -> gated delta rule (recurrent state)
                            -> gated RMSNorm (sigmoid output gate) -> o_proj;
                            DSA layers: MLA (NoPE: mla_use_nope) with a LATENT cache, DSA indexer (layernorm key, weights
                            * dI^-0.5 * HI^-0.5, ReLU scores, top-k) -> sparse attention over the latent cache ->
                            sigmoid output gate -> o_proj)
                        -> AttnRes (pre-MLP) -> FFN (layer 0: dense SiTU-GLU; others: sigmoid routing + bias, renorm,
                           latent MoE: down_proj -> experts (SiTU-GLU) in latent space -> RMSNorm -> up_proj, + shared
                           experts (SiTU-GLU))
  -> final AttnRes -> RMSNorm -> lm_head.
Device path ("VOID"): the C kernels of src/vz_ops2.c / src/vz_kimi.c + fp32 matrix products.
Reference: an INDEPENDENT float64 numpy implementation written from the same public definitions (non-absorbed MLA,
explicit delta-rule matrices, own top-k), not a transcription of the C code.
Also checked: prefill of T tokens == prefill of T-1 tokens + one decode step with the carried conv / recurrent / KV
state (incremental execution).
    python3 tools/vz_kimi_prog.py      -> results/kimi/kimi_program.json
"""
import ctypes as C
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import vz_lib  # noqa: E402

LIB = vz_lib.lib()
fp, ip = C.POINTER(C.c_float), C.POINTER(C.c_int32)
LIB.vz_linattn.argtypes = [C.c_int] * 4 + [fp] * 6 + [C.c_int, fp]
LIB.vz_dsa_select.argtypes = [C.c_int, C.c_int, fp, fp, fp, C.c_int, C.c_int, C.c_int, ip, ip]
LIB.vz_route_sigmoid.argtypes = [C.c_int] * 3 + [fp, fp, C.c_int, C.c_int, C.c_int, C.c_float, ip, fp]
LIB.vz_k_situ_mul.argtypes = [C.c_int, fp, fp, C.c_float, C.c_float, fp]
LIB.vz_k_conv.argtypes = [C.c_int] * 3 + [fp, fp, fp, fp]
LIB.vz_k_gate.argtypes = [C.c_int] * 3 + [fp, fp, fp, C.c_float, fp]
LIB.vz_k_l2norm.argtypes = [C.c_int] * 3 + [fp, C.c_float]
LIB.vz_k_rmsnorm_gated.argtypes = [C.c_int] * 3 + [fp, fp, fp, C.c_float, fp]
LIB.vz_k_layernorm.argtypes = [C.c_int, C.c_int, fp, fp, fp, C.c_float, fp]
LIB.vz_k_attn_res.argtypes = [C.c_int] * 3 + [fp, fp, fp, C.c_int, C.c_int, fp, fp, fp, C.c_float, C.c_float, fp]
LIB.vz_mla_sparse.argtypes = [C.c_int] * 5 + [fp] * 5 + [ip, ip, C.c_int, C.c_int, C.c_int, C.c_float, fp]


def P(a):
    if a is None:
        return None
    return a.ctypes.data_as(ip if a.dtype == np.int32 else fp)


def chk(rc, name):
    if rc:
        raise RuntimeError(f"{name} failed ({rc})")


# Kimi K3.1 STRUCTURE with tiny sizes (real values in comments)
CFG = dict(d=64, vocab=97, L=7, blk=3,                       # 7168, 160K, 93 layers, attn_res_block_size 12
           kda_H=2, kda_hd=16, conv=4, lb=-5.0,              # 96 heads x 128, conv 4, gate_lower_bound -5
           H=2, q_lora=32, r=16, dn=8, dr=4, dv=8,           # 96 heads, q_lora 1536, kv_lora 512, nope 128, rope 64, v 128
           HI=2, dI=8, topk=5,                               # index heads 32, dim 128, index_topk 2048
           E=8, k=3, lat=24, eff=16, n_shared=2, dense_ff=48,  # 896 experts, top-16, latent 3584, 3072, 2 shared, 33792
           situ_beta=4.0, situ_lbeta=25.0, eps=1e-5)
FULL = (2, 5, 6)          # 0-based layers with DSA attention (Kimi: every 4th layer and the last; scaled down)


def make_weights(c, seed=0):
    rng = np.random.default_rng(seed)

    def m(o, i, s=1.0):
        return (rng.standard_normal((o, i)) * s / math.sqrt(i)).astype(np.float32)

    def v(n, lo=0.8, hi=1.2):
        return rng.uniform(lo, hi, n).astype(np.float32)
    d, W = c["d"], {}
    W["emb"] = (rng.standard_normal((c["vocab"], d)) * 0.5).astype(np.float32)
    W["lm"] = m(c["vocab"], d)
    W["norm"] = v(d)
    W["out_res_norm"], W["out_res_proj"] = v(d), (rng.standard_normal(d) * 0.3).astype(np.float32)
    pk = c["kda_H"] * c["kda_hd"]
    for l in range(c["L"]):
        p = f"{l}."
        for n in ("in_norm", "post_norm", "sa_res_norm", "mlp_res_norm"):
            W[p + n] = v(d)
        W[p + "sa_res_proj"] = (rng.standard_normal(d) * 0.3).astype(np.float32)
        W[p + "mlp_res_proj"] = (rng.standard_normal(d) * 0.3).astype(np.float32)
        if l in FULL:
            H, qd = c["H"], c["dn"] + c["dr"]
            W[p + "q_a"], W[p + "q_a_norm"] = m(c["q_lora"], d), v(c["q_lora"])
            W[p + "q_b"] = m(H * qd, c["q_lora"])
            W[p + "kv_a"], W[p + "kv_a_norm"] = m(c["r"] + c["dr"], d), v(c["r"])
            W[p + "Wuk"], W[p + "Wuv"] = m(H * c["dn"], c["r"]), m(H * c["dv"], c["r"])
            W[p + "wqI"], W[p + "wkI"], W[p + "wI"] = m(c["HI"] * c["dI"], c["q_lora"]), m(c["dI"], d), m(c["HI"], d)
            W[p + "kI_w"], W[p + "kI_b"] = v(c["dI"]), (rng.standard_normal(c["dI"]) * 0.1).astype(np.float32)
            W[p + "g_proj"], W[p + "o"] = m(H * c["dv"], d), m(d, H * c["dv"])
        else:
            for n in ("q", "k", "v", "g"):
                W[p + "w" + n] = m(pk, d)
            W[p + "conv"] = (rng.standard_normal((3 * pk, c["conv"])) * 0.5).astype(np.float32)
            W[p + "f_a"], W[p + "f_b"], W[p + "b"] = m(c["kda_hd"], d), m(pk, c["kda_hd"]), m(c["kda_H"], d)
            W[p + "A_log"] = rng.uniform(-1, 1, c["kda_H"]).astype(np.float32)
            W[p + "dt_bias"] = (rng.standard_normal(pk) * 0.5).astype(np.float32)
            W[p + "o_norm"], W[p + "o"] = v(c["kda_hd"]), m(d, pk)
        if l == 0:
            W[p + "gate"], W[p + "up"], W[p + "down"] = m(c["dense_ff"], d), m(c["dense_ff"], d), m(d, c["dense_ff"])
        else:
            E, sff = c["E"], c["eff"] * c["n_shared"]
            W[p + "router"], W[p + "rbias"] = m(E, d), (rng.standard_normal(E) * 0.2).astype(np.float32)
            W[p + "lat_down"], W[p + "lat_norm"], W[p + "lat_up"] = m(c["lat"], d), v(c["lat"]), m(d, c["lat"])
            for e in range(E):
                W[p + f"e{e}.w1"], W[p + f"e{e}.w3"] = m(c["eff"], c["lat"]), m(c["eff"], c["lat"])
                W[p + f"e{e}.w2"] = m(c["lat"], c["eff"])
            W[p + "sh_gate"], W[p + "sh_up"], W[p + "sh_down"] = m(sff, d), m(sff, d), m(d, sff)
    return W


# ====================================================================================== device path (C kernels)
class VoidKimi:
    def __init__(self, c, W, max_seq=64):
        self.c, self.W = c, W
        self.reset(max_seq)

    def reset(self, max_seq=64):
        c = self.c
        pk = c["kda_H"] * c["kda_hd"]
        self.pos = 0
        self.conv = {l: np.zeros((3 * pk, c["conv"] - 1), np.float32) for l in range(c["L"]) if l not in FULL}
        self.S = {l: np.zeros((c["kda_H"], c["kda_hd"], c["kda_hd"]), np.float32) for l in range(c["L"]) if l not in FULL}
        self.cache = {l: dict(c=np.zeros((max_seq, c["r"]), np.float32), kr=np.zeros((max_seq, c["dr"]), np.float32),
                              kI=np.zeros((max_seq, c["dI"]), np.float32)) for l in FULL}

    @staticmethod
    def mm(x, w):
        return np.ascontiguousarray(x @ w.T, dtype=np.float32)

    def rms(self, x, w):
        x = x.astype(np.float32)
        return (x / np.sqrt((x * x).mean(-1, keepdims=True) + np.float32(self.c["eps"])) * w).astype(np.float32)

    def situ(self, g, u):
        out = np.empty_like(g)
        chk(LIB.vz_k_situ_mul(g.size, P(np.ascontiguousarray(g)), P(np.ascontiguousarray(u)), self.c["situ_beta"],
                              self.c["situ_lbeta"], P(out)), "situ")
        return out

    def kda(self, l, x):
        c, W, p = self.c, self.W, f"{l}."
        T, H, D = x.shape[0], c["kda_H"], c["kda_hd"]
        pk = H * D
        qkv = np.concatenate([self.mm(x, W[p + "wq"]), self.mm(x, W[p + "wk"]), self.mm(x, W[p + "wv"])], 1)
        qkv = np.ascontiguousarray(qkv)
        y = np.empty_like(qkv)
        chk(LIB.vz_k_conv(T, 3 * pk, c["conv"], P(qkv), P(W[p + "conv"]), P(self.conv[l]), P(y)), "conv")
        q, k, v = (np.ascontiguousarray(y[:, i * pk:(i + 1) * pk]) for i in range(3))
        chk(LIB.vz_k_l2norm(T, H, D, P(q), 1e-6), "l2q")
        chk(LIB.vz_k_l2norm(T, H, D, P(k), 1e-6), "l2k")
        q *= np.float32(D ** -0.5)
        gin = self.mm(self.mm(x, W[p + "f_a"]), W[p + "f_b"])
        g = np.empty_like(gin)
        chk(LIB.vz_k_gate(T, H, D, P(gin), P(W[p + "A_log"]), P(W[p + "dt_bias"]), c["lb"], P(g)), "gate")
        beta = (1.0 / (1.0 + np.exp(-self.mm(x, W[p + "b"])))).astype(np.float32)
        o = np.empty((T, pk), np.float32)
        chk(LIB.vz_linattn(H, D, D, 1, P(self.S[l]), P(q), P(k), P(v), P(g), P(beta), T, P(o)), "linattn")
        og = self.mm(x, W[p + "wg"])
        on = np.empty_like(o)
        chk(LIB.vz_k_rmsnorm_gated(T, H, D, P(o), P(og), P(W[p + "o_norm"]), c["eps"], P(on)), "o_norm")
        return self.mm(on, W[p + "o"])

    def dsa(self, l, x):
        c, W, p, cc = self.c, self.W, f"{l}.", self.cache[l]
        T, H, pos = x.shape[0], c["H"], self.pos
        qa = self.rms(self.mm(x, W[p + "q_a"]), W[p + "q_a_norm"])
        q = self.mm(qa, W[p + "q_b"])                                   # NoPE: no rotation (mla_use_nope)
        kva = self.mm(x, W[p + "kv_a"])
        cc["c"][pos:pos + T] = self.rms(kva[:, :c["r"]], W[p + "kv_a_norm"])
        cc["kr"][pos:pos + T] = kva[:, c["r"]:]
        qI = self.mm(qa, W[p + "wqI"])
        kraw = self.mm(x, W[p + "wkI"])
        kI = np.empty_like(kraw)
        chk(LIB.vz_k_layernorm(T, c["dI"], P(kraw), P(W[p + "kI_w"]), P(W[p + "kI_b"]), 1e-5, P(kI)), "ln")
        cc["kI"][pos:pos + T] = kI
        wI = (self.mm(x, W[p + "wI"]) * np.float32(c["dI"] ** -0.5 * c["HI"] ** -0.5)).astype(np.float32)
        sel = np.empty((T, c["topk"]), np.int32)
        nsel = np.empty(T, np.int32)
        chk(LIB.vz_dsa_select(c["HI"], c["dI"], P(qI), P(wI), P(cc["kI"]), pos, T, c["topk"], P(sel), P(nsel)), "sel")
        out = np.empty((T, H * c["dv"]), np.float32)
        chk(LIB.vz_mla_sparse(H, c["dn"], c["dr"], c["dv"], c["r"], P(q), P(cc["c"]), P(cc["kr"]), P(W[p + "Wuk"]),
                              P(W[p + "Wuv"]), P(sel), P(nsel), c["topk"], pos, T,
                              np.float32((c["dn"] + c["dr"]) ** -0.5), P(out)), "mla_sparse")
        gate = (1.0 / (1.0 + np.exp(-self.mm(x, W[p + "g_proj"])))).astype(np.float32)
        self.last_sel = getattr(self, "last_sel", {})
        self.last_sel[l] = [list(sel[t][:nsel[t]]) for t in range(T)]
        return self.mm(out * gate, W[p + "o"])

    def ffn(self, l, x):
        c, W, p = self.c, self.W, f"{l}."
        if l == 0:
            return self.mm(self.situ(self.mm(x, W[p + "gate"]), self.mm(x, W[p + "up"])), W[p + "down"])
        T = x.shape[0]
        lg = self.mm(x, W[p + "router"])
        ids = np.empty((T, c["k"]), np.int32)
        wt = np.empty((T, c["k"]), np.float32)
        chk(LIB.vz_route_sigmoid(T, c["E"], c["k"], P(lg), P(W[p + "rbias"]), 1, 1, 1, 1.0, P(ids), P(wt)), "route")
        lat = self.mm(x, W[p + "lat_down"])
        acc = np.zeros((T, c["lat"]), np.float32)
        for t in range(T):
            for j in range(c["k"]):
                e = int(ids[t, j])
                h = self.situ(self.mm(lat[t:t + 1], W[p + f"e{e}.w1"]), self.mm(lat[t:t + 1], W[p + f"e{e}.w3"]))
                acc[t] += wt[t, j] * self.mm(h, W[p + f"e{e}.w2"])[0]
        routed = self.mm(self.rms(acc, W[p + "lat_norm"]), W[p + "lat_up"])
        shared = self.mm(self.situ(self.mm(x, W[p + "sh_gate"]), self.mm(x, W[p + "sh_up"])), W[p + "sh_down"])
        self.last_ids = getattr(self, "last_ids", {})
        self.last_ids[l] = ids.tolist()
        return (routed + shared).astype(np.float32)

    def attn_res(self, prefix, delta, blocks, nblk, widx, nw, qw, ow, oeps):
        T, d = prefix.shape
        out = np.empty_like(prefix)
        chk(LIB.vz_k_attn_res(T, d, blocks.shape[1], P(prefix), P(delta), P(blocks), nblk, widx, P(nw), P(qw), P(ow),
                              self.c["eps"], oeps, P(out)), "attn_res")
        return out

    def forward(self, tokens):
        c, W = self.c, self.W
        S = c["blk"]
        nb = -(-c["L"] // S)
        T = len(tokens)
        prefix = np.ascontiguousarray(W["emb"][tokens])
        blocks = np.zeros((T, nb, c["d"]), np.float32)
        hidden = None
        for l in range(c["L"]):
            p = f"{l}."
            wr = l % S == 0
            h = self.attn_res(prefix, hidden, blocks, -(-l // S), l // S if wr else -1, W[p + "sa_res_norm"],
                              W[p + "sa_res_proj"], W[p + "in_norm"], c["eps"])
            a = self.dsa(l, h) if l in FULL else self.kda(l, h)
            if wr:
                prefix, delta = np.ascontiguousarray(a), None
            else:
                delta = np.ascontiguousarray(a)
            h = self.attn_res(prefix, delta, blocks, -(-l // S) + int(wr), -1, W[p + "mlp_res_norm"], W[p + "mlp_res_proj"],
                              W[p + "post_norm"], c["eps"])
            hidden = np.ascontiguousarray(self.ffn(l, h))
        x = self.attn_res(prefix, hidden, blocks, nb, -1, W["out_res_norm"], W["out_res_proj"], None, 0.0)
        self.pos += T
        return self.mm(self.rms(x, W["norm"]), W["lm"])


# ====================================================================================== independent float64 reference
def ref_forward(c, W, tokens):
    W = {k: v.astype(np.float64) for k, v in W.items()}
    T, d, S = len(tokens), c["d"], c["blk"]
    eps = c["eps"]
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))                                    # noqa: E731

    def rms(x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w

    def situ(g, u):
        b, lb = c["situ_beta"], c["situ_lbeta"]
        return b * np.tanh(g / b) * sig(g) * (lb * np.tanh(u / lb))

    def attn_res(sources, nw, qw, ow, oeps):
        out = []
        for t in range(T):
            V = np.array([s[t] for s in sources])                            # (n, d)
            lg = (V @ (nw * qw)) / np.sqrt((V * V).mean(1) + eps)
            p = np.exp(lg - lg.max())
            p /= p.sum()
            m = p @ V
            out.append(m / np.sqrt((m * m).mean() + oeps) * ow if ow is not None else m)
        return np.array(out)

    def kda(l, x):
        p, H, D, Wc = f"{l}.", c["kda_H"], c["kda_hd"], c["conv"]
        pk = H * D
        raw = np.concatenate([x @ W[p + "wq"].T, x @ W[p + "wk"].T, x @ W[p + "wv"].T], 1)
        pad = np.vstack([np.zeros((Wc - 1, 3 * pk)), raw])
        conv = np.array([[pad[t:t + Wc, ch] @ W[p + "conv"][ch] for ch in range(3 * pk)] for t in range(T)])
        y = conv * sig(conv)
        q, k, v = y[:, :pk].reshape(T, H, D), y[:, pk:2 * pk].reshape(T, H, D), y[:, 2 * pk:].reshape(T, H, D)
        q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) * D ** -0.5
        k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
        z = (x @ W[p + "f_a"].T) @ W[p + "f_b"].T + W[p + "dt_bias"]
        g = (c["lb"] * sig(np.exp(np.repeat(W[p + "A_log"], D)) * z)).reshape(T, H, D)
        beta = sig(x @ W[p + "b"].T)
        o = np.zeros((T, H, D))
        for h in range(H):
            Sm = np.zeros((D, D))                                             # S[key][value]
            for t in range(T):
                Sm = np.diag(np.exp(g[t, h])) @ Sm
                u = beta[t, h] * (v[t, h] - Sm.T @ k[t, h])
                Sm = Sm + np.outer(k[t, h], u)
                o[t, h] = Sm.T @ q[t, h]
        gt = (x @ W[p + "wg"].T).reshape(T, H, D)
        on = o / np.sqrt((o * o).mean(-1, keepdims=True) + eps) * W[p + "o_norm"] * sig(gt)
        return on.reshape(T, pk) @ W[p + "o"].T, None

    def dsa(l, x):
        p, H = f"{l}.", c["H"]
        dn, dr, dv, r = c["dn"], c["dr"], c["dv"], c["r"]
        qa = rms(x @ W[p + "q_a"].T, W[p + "q_a_norm"])
        q = (qa @ W[p + "q_b"].T).reshape(T, H, dn + dr)
        kva = x @ W[p + "kv_a"].T
        cl, kr = rms(kva[:, :r], W[p + "kv_a_norm"]), kva[:, r:]
        knope = np.einsum("jr,hir->jhi", cl, W[p + "Wuk"].reshape(H, dn, r))   # NON-absorbed MLA
        vv = np.einsum("jr,hir->jhi", cl, W[p + "Wuv"].reshape(H, dv, r))
        qI = (qa @ W[p + "wqI"].T).reshape(T, c["HI"], c["dI"])
        kr_ = x @ W[p + "wkI"].T
        mu, var = kr_.mean(1, keepdims=True), kr_.var(1, keepdims=True)
        kI = (kr_ - mu) / np.sqrt(var + 1e-5) * W[p + "kI_w"] + W[p + "kI_b"]
        wI = (x @ W[p + "wI"].T) * c["dI"] ** -0.5 * c["HI"] ** -0.5
        out, sels = np.zeros((T, H, dv)), []
        for t in range(T):
            sc = np.array([(wI[t] * np.maximum(qI[t] @ kI[s], 0)).sum() for s in range(t + 1)])
            sel = sorted(np.argsort(-sc, kind="stable")[:c["topk"]].tolist())
            sels.append(sel)
            for h in range(H):
                lg = np.array([q[t, h, :dn] @ knope[j, h] + q[t, h, dn:] @ kr[j] for j in sel]) * (dn + dr) ** -0.5
                pr = np.exp(lg - lg.max())
                pr /= pr.sum()
                out[t, h] = pr @ vv[sel, h]
        gate = sig(x @ W[p + "g_proj"].T)
        return (out.reshape(T, H * dv) * gate) @ W[p + "o"].T, sels

    def ffn(l, x):
        p = f"{l}."
        if l == 0:
            return situ(x @ W[p + "gate"].T, x @ W[p + "up"].T) @ W[p + "down"].T, None
        s = sig(x @ W[p + "router"].T)
        key = s + W[p + "rbias"]
        lat = x @ W[p + "lat_down"].T
        acc, all_ids = np.zeros((T, c["lat"])), []
        for t in range(T):
            ids = np.argsort(-key[t], kind="stable")[:c["k"]]
            w = s[t, ids] / s[t, ids].sum()
            all_ids.append(ids.tolist())
            for e, we in zip(ids, w):
                acc[t] += we * (situ(lat[t] @ W[p + f"e{e}.w1"].T, lat[t] @ W[p + f"e{e}.w3"].T) @ W[p + f"e{e}.w2"].T)
        routed = rms(acc, W[p + "lat_norm"]) @ W[p + "lat_up"].T
        shared = situ(x @ W[p + "sh_gate"].T, x @ W[p + "sh_up"].T) @ W[p + "sh_down"].T
        return routed + shared, all_ids

    prefix = W["emb"][tokens]
    blocks, hidden, info = {}, None, {"sel": {}, "ids": {}}
    nb = -(-c["L"] // S)
    for l in range(c["L"]):
        p = f"{l}."
        if hidden is not None:
            prefix = prefix + hidden
        if l % S == 0:
            blocks[l // S] = prefix
        h = attn_res([blocks[i] for i in range(-(-l // S))] + [prefix], W[p + "sa_res_norm"], W[p + "sa_res_proj"],
                     W[p + "in_norm"], eps)
        a, sel = dsa(l, h) if l in FULL else kda(l, h)
        if sel is not None:
            info["sel"][l] = sel
        prefix = a if l % S == 0 else prefix + a
        nbm = -(-l // S) + int(l % S == 0)
        h = attn_res([blocks[i] for i in range(nbm)] + [prefix], W[p + "mlp_res_norm"], W[p + "mlp_res_proj"],
                     W[p + "post_norm"], eps)
        hidden, ids = ffn(l, h)
        if ids is not None:
            info["ids"][l] = ids
    prefix = prefix + hidden
    x = attn_res([blocks[i] for i in range(nb)] + [prefix], W["out_res_norm"], W["out_res_proj"], None, 0.0)
    return rms(x, W["norm"]) @ W["lm"].T, info


def main(T=12):
    c = CFG
    W = make_weights(c)
    tokens = np.random.default_rng(1).integers(0, c["vocab"], T)
    dev = VoidKimi(c, W)
    lg = dev.forward(tokens)
    ref, info = ref_forward(c, W, tokens)
    rel = float(np.abs(lg - ref).max() / np.abs(ref).max())
    sel_ok = all(dev.last_sel[l] == info["sel"][l] for l in FULL)
    ids_ok = all(sorted(map(sorted, dev.last_ids[l])) == sorted(map(sorted, info["ids"][l])) for l in info["ids"])
    sparse = any(len(s) < t + 1 for l in FULL for t, s in enumerate(info["sel"][l]))
    # incremental: T-1 prefill + 1 decode step with the carried conv / recurrent / latent-cache state
    inc = VoidKimi(c, W)
    inc.forward(tokens[:-1])
    lg1 = inc.forward(tokens[-1:])
    rel_inc = float(np.abs(lg1[0] - lg[-1]).max() / np.abs(lg[-1]).max())
    res = dict(label="MEASURED-CPU, tiny RANDOM-weight model with the Kimi K3.1 structure; NOT the Kimi model",
               config=c, dsa_layers=list(FULL), tokens=tokens.tolist(), rel_err_logits_vs_f64=rel,
               dsa_selection_equal=sel_ok, dsa_sparse_exercised=sparse, routing_equal=ids_ok,
               rel_err_decode_vs_prefill=rel_inc, argmax_equal=bool((lg.argmax(1) == ref.argmax(1)).all()))
    os.makedirs(os.path.join(ROOT, "results", "kimi"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "kimi", "kimi_program.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
