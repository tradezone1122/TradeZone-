#!/usr/bin/env python3
"""VOID ZERO — the non-matmul part of REAL Kimi K3.1 layers on the VZX-H v2 engine RTL (HDL-SIM, Verilator).

Input: tools/vz_kimi_capture.py output (real weights, real prompt). Every stage below runs on rtl/vz_engine2.sv as a
program of VPUD instructions (SIMD VPU microcode ops already in the RTL: ADD MUL SCALE ADDS EXP SIGMOID SILU RSQRT AXPY
SUMSQ DOT MAX SUBS SUM RECIP VM — no new hardware op), checked bit for bit against the device model
(tools/vz_a5.py seq2_exec) for every program chunk, and compared with the VOID CPU result (C kernels) and an
independent float64 computation:
  kda.conv     short causal depthwise conv (width 4) + SiLU over q|k|v (36864 channels), zero initial state
  kda.l2norm   per-head L2 norm of q and k (eps 1e-6), q * 128^-0.5           (input: the HDL conv output)
  kda.gate     g = lower_bound * sigmoid(exp(A_log) * (gin + dt_bias)); beta = sigmoid(b_proj x)
  kda.delta    gated delta rule over the prompt, 96 heads x 128 x 128 state   (inputs: HDL l2norm / conv / gate outputs)
  kda.onorm    gated RMSNorm, sigmoid output gate                               (input: HDL delta-rule output)
  situ         SiTU-GLU activation of the dense FFN of layer 0, composed: b tanh(g/b) = 2b sigmoid(2g/b) - b
  attn_res     Block Attention Residual (the 4 AttnRes calls of layers 0 and 1)
  expert       real routed experts of the first MoE layer: QMVD MXFP4 w1, w3 (x reused), SiTU on the VPU, QMVD w2
The KDA stages are CHAINED: each consumes the previous stage's HDL output, so the reported error is end to end over
the KDA core. The BF16 projections (q/k/v/f/b/g/o) are inputs here (captured CPU values): BF16 QMV is a separate item.
Labels: HDL-SIM cycles only (testbench memory latency 0); no frequency, no time.
    python3 tools/vz_kimi_hdl_layer.py results/kimi_k31/capture_paris.npz results/kimi_k31/capture_paris_hdl_layer.json
"""
import json
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vz_a5 as A  # noqa: E402
import vz_vpu as V  # noqa: E402

AW, L, DMAX, IAW, QACT_AW = 20, 16, 256, 12, 6
N = 1 << AW
DESC = 8                                   # VPUD descriptor words
QDESC0 = 8 * (1 << IAW)                    # VPUD descriptors [0, 32768), QMVD descriptors [32768, 65536):
DATA0 = 1 << 16                            # below 2^16 (16-bit instruction field); data above
CH = (1 << IAW) - 1
OPS = dict(V.VOP, MV=16, VM=17)
TMP = tempfile.mkdtemp(prefix="kimihdl_")
EXT = os.path.join(TMP, "empty.bin")
with open(EXT, "wb") as f:
    f.write(b"\0" * 64)


def u32(a):
    return np.ascontiguousarray(np.asarray(a, np.float32)).view(np.uint32)


def f32(a):
    return np.asarray(a, np.uint32).view(np.float32)


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


class Img:
    """data memory image + allocator + command list"""

    def __init__(self):
        self.mem = np.zeros(N, np.uint32)
        self.top = DATA0
        self.cmds = []
        self.consts = {}

    def alloc(self, n, init=None):
        a = self.top
        self.top += int(n)
        assert self.top <= N, f"memory image full ({self.top} > {N})"
        if init is not None:
            self.mem[a:a + n] = u32(np.asarray(init, np.float32).reshape(-1))
        return a

    def c(self, v):
        v = float(np.float32(v))
        if v not in self.consts:
            self.consts[v] = self.alloc(1, [v])
        return self.consts[v]

    def op(self, name, n, a=0, b=0, d=0, s=0, rows=0, stride=0):
        assert 0 < n <= 0xFFFF
        self.cmds.append((OPS[name], n, a, b, d, s, rows, stride))

    def get(self, a, n):
        return f32(self.mem[a:a + n]).copy()


class Runner:
    def __init__(self, exe=None):
        t0 = time.time()
        self.exe = exe or A.compile_engine2(AW, L, DMAX, IAW=IAW, QACT_AW=QACT_AW, QMX=1)
        self.build_s = round(time.time() - t0, 1)

    def run(self, img, ext=EXT, prog_extra=None):
        """execute img.cmds (VPUD) in chunks of at most 2^IAW - 1 instructions; memory carried between chunks; each
        chunk's memory == model. prog_extra: optional list of (instruction, descriptor words, address) for QMVD."""
        extb = A.read_bytes(ext)
        cyc, chunks, allbit = 0, 0, True
        items = prog_extra if prog_extra is not None else [("VPUD", c) for c in img.cmds]
        for i in range(0, len(items), CH):
            part = items[i:i + CH]
            P = []
            for j, (kind, c) in enumerate(part):
                a = DESC * j if kind == "VPUD" else None
                if kind == "VPUD":
                    img.mem[a:a + DESC] = np.array(c, np.uint32)
                    P.append(A.h2_ins("VPUD", a=a))
                else:                                            # QMVD: descriptor of 11 words at c[0]
                    img.mem[c[0]:c[0] + 11] = np.array(c[1], np.uint32)
                    P.append(A.h2_ins("QMVD", a=c[0]))
            P.append(A.h2_ins("END"))
            ref = img.mem.copy()
            ms = A.seq2_exec(ref, P, extb, L=L, DMAX=DMAX, QACT_AW=QACT_AW, QMX=1)
            assert ms["err"] == "done", ms
            top = img.top                                        # load / dump only the words in use (the testbench
            assert not ref[top:].any()                           # moves them one per cycle); nothing written above
            out, st, _, _ = A.run_tb_engine2(img.mem, P, ext, AW=AW, L=L, DMAX=DMAX, exe=self.exe, nload=top, ndump=top)
            assert st["err"] == 0, st
            bit = bool(np.array_equal(out[:top], ref[:top]))
            allbit &= bit
            img.mem[:top] = out[:top]
            cyc += st["cycles"]
            chunks += 1
        img.cmds = []
        return dict(cycles=int(cyc), programs=chunks, instructions=len(items), memory_bit_exact_vs_model=allbit)


sig = lambda z: 1.0 / (1.0 + np.exp(-z))                         # noqa: E731


# ---------------------------------------------------------------------------------------------- KDA stages
def st_conv(R, z, l):
    qkv, cw = z[f"kda{l}.qkv"], z[f"kda{l}.conv_w"]
    assert not z[f"kda{l}.conv_state_in"].any()                    # prompt from position 0: zero initial state
    T, C = qkv.shape
    W = cw.shape[1]
    img = Img()
    xa = img.alloc((T + W - 1) * C, np.vstack([np.zeros((W - 1, C), np.float32), qkv]))
    wa = [img.alloc(C, cw[:, j]) for j in range(W)]
    ya = img.alloc(T * C)
    tmp = img.alloc(C)
    for t in range(T):
        y = ya + t * C
        img.op("MUL", C, wa[0], xa + t * C, y)                     # a = w0 x[t-3]  (== 0 + w0 x[t-3])
        for j in range(1, W):
            img.op("MUL", C, wa[j], xa + (t + j) * C, tmp)
            img.op("ADD", C, y, tmp, y)
        img.op("SILU", C, y, 0, y)
    r = R.run(img)
    y = img.get(ya, T * C).reshape(T, C)
    pad = np.vstack([np.zeros((W - 1, C)), qkv.astype(np.float64)])
    a64 = sum(cw[:, j].astype(np.float64) * pad[j:j + T] for j in range(W))
    r.update(rel_vs_cpu_void=rel(y, z[f"kda{l}.conv_out"]), rel_vs_float64=rel(y, a64 * sig(a64)),
             cpu_void_rel_vs_float64=rel(z[f"kda{l}.conv_out"], a64 * sig(a64)))
    return y, r


def st_l2norm(R, z, l, conv):
    H, D = 96, 128
    T = conv.shape[0]
    pk = H * D
    img = Img()
    qa = img.alloc(T * pk, conv[:, :pk])
    ka = img.alloc(T * pk, conv[:, pk:2 * pk])
    ss = img.alloc(1)
    eps, qs = img.c(1e-6), img.c(np.float32(D ** -0.5))
    for base, isq in ((qa, True), (ka, False)):
        for r in range(T * H):
            v = base + r * D
            img.op("SUMSQ", D, v, 0, ss)
            img.op("ADDS", 1, ss, 0, ss, eps)
            img.op("RSQRT", 1, ss, 0, ss)
            img.op("SCALE", D, v, 0, v, ss)
            if isq:
                img.op("SCALE", D, v, 0, v, qs)
    r = R.run(img)
    q, k = img.get(qa, T * pk).reshape(T, pk), img.get(ka, T * pk).reshape(T, pk)

    def l2(x):
        x = x.astype(np.float64).reshape(T, H, D)
        return (x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)).reshape(T, pk)
    q64, k64 = l2(conv[:, :pk]) * D ** -0.5, l2(conv[:, pk:2 * pk])
    r.update(rel_vs_cpu_void_q=rel(q, z[f"kda{l}.q"]), rel_vs_cpu_void_k=rel(k, z[f"kda{l}.k"]),
             rel_vs_float64_same_input_q=rel(q, q64), rel_vs_float64_same_input_k=rel(k, k64))
    return q, k, r


def st_gate(R, z, l):
    H, D = 96, 128
    gin, A_log, dtb, blog = z[f"kda{l}.gin"], z[f"kda{l}.A_log"], z[f"kda{l}.dt_bias"], z[f"kda{l}.beta_logit"]
    T, pk = gin.shape
    img = Img()
    ga = img.alloc(T * pk, gin)
    da = img.alloc(pk, dtb)
    aa = img.alloc(H, A_log)
    ba = img.alloc(T * H, blog)
    lb = img.c(-5.0)
    img.op("EXP", H, aa, 0, aa)
    for t in range(T):
        g = ga + t * pk
        img.op("ADD", pk, g, da, g)
        for h in range(H):
            img.op("SCALE", D, g + h * D, 0, g + h * D, aa + h)
        img.op("SIGMOID", pk, g, 0, g)
        img.op("SCALE", pk, g, 0, g, lb)
    img.op("SIGMOID", T * H, ba, 0, ba)
    r = R.run(img)
    g, beta = img.get(ga, T * pk).reshape(T, pk), img.get(ba, T * H).reshape(T, H)
    zz = gin.astype(np.float64) + dtb.astype(np.float64)
    g64 = -5.0 * sig(np.repeat(np.exp(A_log.astype(np.float64)), D) * zz)
    r.update(rel_vs_cpu_void_g=rel(g, z[f"kda{l}.g"]), rel_vs_float64_g=rel(g, g64),
             rel_vs_cpu_void_beta=rel(beta, z[f"kda{l}.beta"]), rel_vs_float64_beta=rel(beta, sig(blog.astype(np.float64))))
    return g, beta, r


def _delta_head(args):
    """one KDA head over all T tokens as one engine program (its own small memory image)"""
    exe, h, q, k, v, g, beta = args
    D = 128
    T = q.shape[0]
    R = Runner(exe)
    img = Img()
    qa, ka, va, ga = (img.alloc(T * D, x) for x in (q, k, v, g))
    bt = img.alloc(T, beta)
    S = img.alloc(D * D)
    oa = img.alloc(T * D)
    eg, w = img.alloc(D), img.alloc(D)
    m1 = img.c(-1.0)
    for t in range(T):
        off = t * D
        img.op("EXP", D, ga + off, 0, eg)                               # decay a_i = exp(g_i)
        for i in range(D):
            img.op("SCALE", D, S + i * D, 0, S + i * D, eg + i)          # S[i][:] *= a_i
        img.op("VM", D, ka + off, S, w, rows=D, stride=D)              # w = S^T k
        img.op("AXPY", D, w, va + off, w, m1)                          # v - w
        img.op("SCALE", D, w, 0, w, bt + t)                             # u = beta (v - S^T k)
        for i in range(D):
            img.op("AXPY", D, w, S + i * D, S + i * D, ka + off + i)   # S[i][:] += k_i u
        img.op("VM", D, qa + off, S, oa + off, rows=D, stride=D)       # o = S^T q
    r = R.run(img)
    return h, img.get(oa, T * D).reshape(T, D), img.get(S, D * D).reshape(D, D), r


def st_delta(R, z, l, q, k, v, g, beta, workers=3):
    import concurrent.futures as cf
    H, D = 96, 128
    T = q.shape[0]
    assert not z[f"kda{l}.S_in"].any()
    o = np.empty((T, H * D), np.float32)
    S_out = np.empty((H, D, D), np.float32)
    tot = dict(cycles=0, programs=0, instructions=0, memory_bit_exact_vs_model=True, cycles_per_head=[])
    sl = lambda h: slice(h * D, (h + 1) * D)                         # noqa: E731
    jobs = [(R.exe, h, q[:, sl(h)], k[:, sl(h)], v[:, sl(h)], g[:, sl(h)], beta[:, h]) for h in range(H)]
    with cf.ProcessPoolExecutor(workers) as ex:
        for h, oh, Sh, r in ex.map(_delta_head, jobs):
            o[:, sl(h)] = oh
            S_out[h] = Sh
            for kk in ("cycles", "programs", "instructions"):
                tot[kk] += r[kk]
            tot["cycles_per_head"].append(r["cycles"])
            tot["memory_bit_exact_vs_model"] &= r["memory_bit_exact_vs_model"]
            if h % 16 == 0:
                print(f"  delta head {h}: {r}", flush=True)
    return o, S_out, tot


def delta64(q, k, v, g, beta):
    H, D = 96, 128
    T = q.shape[0]
    q, k, v, g = (x.astype(np.float64).reshape(T, H, D) for x in (q, k, v, g))
    o = np.empty((T, H, D))
    S = np.zeros((H, D, D))
    for t in range(T):
        S *= np.exp(g[t])[:, :, None]
        u = beta[t][:, None] * (v[t] - np.einsum("hij,hi->hj", S, k[t]))
        S += k[t][:, :, None] * u[:, None, :]
        o[t] = np.einsum("hij,hi->hj", S, q[t])
    return o.reshape(T, H * D), S


def st_onorm(R, z, l, o, eps):
    H, D = 96, 128
    og, w = z[f"kda{l}.og"], z[f"kda{l}.o_norm_w"]
    T = o.shape[0]
    pk = H * D
    img = Img()
    oa = img.alloc(T * pk, o)
    sa = img.alloc(T * pk, og)
    wa = img.alloc(D, w)
    ss = img.alloc(1)
    invd, ep = img.c(1.0 / D), img.c(eps)
    for t in range(T):
        img.op("SIGMOID", pk, sa + t * pk, 0, sa + t * pk)
    for r_ in range(T * H):
        v = oa + r_ * D
        img.op("SUMSQ", D, v, 0, ss)
        img.op("SCALE", 1, ss, 0, ss, invd)
        img.op("ADDS", 1, ss, 0, ss, ep)
        img.op("RSQRT", 1, ss, 0, ss)
        img.op("SCALE", D, v, 0, v, ss)
        img.op("MUL", D, v, wa, v)
        img.op("MUL", D, v, sa + r_ * D, v)
    r = R.run(img)
    y = img.get(oa, T * pk).reshape(T, pk)
    return y, r


def onorm64(o, og, w, eps):
    H, D = 96, 128
    T = o.shape[0]
    x = o.astype(np.float64).reshape(T, H, D)
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w.astype(np.float64) * sig(og.astype(np.float64).reshape(T, H, D))
    return y.reshape(T, H * D)


# ---------------------------------------------------------------------------------------------- SiTU, AttnRes
def situ_cmds(img, ga, ua, n, b, lb, tanh_op=False):
    """out (in place of g) = b tanh(g/b) sigmoid(g) * lb tanh(u/lb); u overwritten.
    tanh_op False: tanh(y) = 2 sigmoid(2y) - 1 (composed, cancellation near 0: 8.1e-6 on the real layer-0 data);
    tanh_op True : the A10 TANH microprogram (VPU op 21, tools/vz_vpu.py m_tanh) - SIMD VPU / engine2 only."""
    sg = img.alloc(n)
    img.op("SIGMOID", n, ga, 0, sg)
    for a, beta in ((ga, b), (ua, lb)):
        if tanh_op:
            img.op("SCALE", n, a, 0, a, img.c(1.0 / beta))
            img.op("TANH", n, a, 0, a)
            img.op("SCALE", n, a, 0, a, img.c(beta))
            continue
        img.op("SCALE", n, a, 0, a, img.c(2.0 / beta))
        img.op("SIGMOID", n, a, 0, a)
        img.op("SCALE", n, a, 0, a, img.c(2.0 * beta))
        img.op("ADDS", n, a, 0, a, img.c(-beta))
    img.op("MUL", n, ga, sg, ga)
    img.op("MUL", n, ga, ua, ga)


def situ64(g, u, b, lb):
    g, u = g.astype(np.float64), u.astype(np.float64)
    return b * np.tanh(g / b) * sig(g) * (lb * np.tanh(u / lb))


def st_situ(R, z, tanh_op=False):
    g, u, out = z["situ.g"], z["situ.u"], z["situ.out"]
    b, lb = (float(x) for x in z["situ.beta"])
    n = g.size
    img = Img()
    res = np.empty(n, np.float32)
    CHN = 0xFFFF // 64 * 64
    for i in range(0, n, CHN):
        m = min(CHN, n - i)
        ga = img.alloc(m, g.reshape(-1)[i:i + m])
        ua = img.alloc(m, u.reshape(-1)[i:i + m])
        situ_cmds(img, ga, ua, m, b, lb, tanh_op=tanh_op)
        img.__dict__.setdefault("parts", []).append((ga, i, m))
    r = R.run(img)
    for ga, i, m in img.parts:
        res[i:i + m] = img.get(ga, m)
    r64 = situ64(g, u, b, lb).reshape(-1)
    r.update(elements=n, rel_vs_cpu_void=rel(res, out.reshape(-1)), rel_vs_float64=rel(res, r64),
             cpu_void_rel_vs_float64=rel(out.reshape(-1), r64),
             max_abs_err_vs_float64=float(np.abs(res - r64).max()))
    return r


def st_attn_res(R, z, i):
    p = f"attnres{i}."
    prefix, delta, blocks = z[p + "prefix"], z[p + "delta"], z[p + "blocks"]
    nblk, widx = int(z[p + "nblk"][0]), int(z[p + "widx"][0])
    nw, qw, ow = z[p + "norm_w"], z[p + "qk_w"], z[p + "out_w"]
    eps, oeps = (float(x) for x in z[p + "eps"])
    T, d = prefix.shape
    img = Img()
    wq = img.alloc(d, nw)
    qa = img.alloc(d, qw)
    img.op("MUL", d, wq, qa, wq)                                     # norm_w * qk_w
    owa = img.alloc(d, ow) if ow.size else None
    invd, ep, oep = img.c(1.0 / d), img.c(eps), img.c(oeps)
    lg, tmp, mx, sm = img.alloc(nblk + 1), img.alloc(1), img.alloc(1), img.alloc(1)
    outs = []
    for t in range(T):
        P = img.alloc(d, prefix[t])
        if delta.size:
            Dd = img.alloc(d, delta[t])
            img.op("ADD", d, P, Dd, P)
        src = [img.alloc(d, blocks[t, s]) for s in range(nblk)] + [P]
        for s, v in enumerate(src):
            img.op("DOT", d, v, wq, lg + s)
            img.op("SUMSQ", d, v, 0, tmp)
            img.op("SCALE", 1, tmp, 0, tmp, invd)
            img.op("ADDS", 1, tmp, 0, tmp, ep)
            img.op("RSQRT", 1, tmp, 0, tmp)
            img.op("MUL", 1, lg + s, tmp, lg + s)
        img.op("MAX", nblk + 1, lg, 0, mx)
        img.op("SUBS", nblk + 1, lg, 0, lg, mx)
        img.op("EXP", nblk + 1, lg, 0, lg)
        img.op("SUM", nblk + 1, lg, 0, sm)
        img.op("RECIP", 1, sm, 0, sm)
        img.op("SCALE", nblk + 1, lg, 0, lg, sm)
        o = img.alloc(d)
        for s, v in enumerate(src):
            img.op("AXPY", d, v, o, o, lg + s)
        if owa is not None:
            img.op("SUMSQ", d, o, 0, tmp)
            img.op("SCALE", 1, tmp, 0, tmp, invd)
            img.op("ADDS", 1, tmp, 0, tmp, oep)
            img.op("RSQRT", 1, tmp, 0, tmp)
            img.op("SCALE", d, o, 0, o, tmp)
            img.op("MUL", d, o, owa, o)
        outs.append(o)
    r = R.run(img)
    y = np.array([img.get(o, d) for o in outs])
    # float64
    P64 = prefix.astype(np.float64) + (delta.astype(np.float64) if delta.size else 0)
    r64 = []
    for t in range(T):
        Vv = np.array([blocks[t, s].astype(np.float64) for s in range(nblk)] + [P64[t]])
        lgt = (Vv @ (nw.astype(np.float64) * qw)) / np.sqrt((Vv * Vv).mean(1) + eps)
        pp = np.exp(lgt - lgt.max())
        pp /= pp.sum()
        m = pp @ Vv
        r64.append(m / np.sqrt((m * m).mean() + oeps) * ow if ow.size else m)
    r64 = np.array(r64)
    r.update(sources=nblk + 1, tokens=T, d=d, rel_vs_cpu_void=rel(y, z[p + "out"]), rel_vs_float64=rel(y, r64),
             cpu_void_rel_vs_float64=rel(z[p + "out"], r64))
    return r


# ---------------------------------------------------------------------------------------------- real MXFP4 experts
def st_expert(R, z, i):
    p = f"moe.e{i}."
    lat = z["moe.lat"]
    b, lb = (float(x) for x in z["situ.beta"])
    T, K = lat.shape
    W = {w: (z[p + f"{w}_packed"], z[p + f"{w}_scale"]) for w in ("w1", "w3", "w2")}
    Mi = W["w1"][0].shape[0]
    ext = A.ExtImage()
    off = {}
    for w, (pk_, sc) in W.items():
        c, m = A.mx_device_image(pk_, sc)
        off[w] = (ext.add(c), ext.add(m))
    epath = os.path.join(TMP, f"exp{i}.bin")
    ext.write(epath)
    img = Img()
    xa = [img.alloc(K, lat[t]) for t in range(T)]
    h1 = [img.alloc(Mi) for _ in range(T)]
    h3 = [img.alloc(Mi) for _ in range(T)]
    ya = [img.alloc(K) for _ in range(T)]
    items = []
    dsc = QDESC0                                              # QMVD descriptors (11 words) below 2^16
    for t in range(T):
        items.append(("QMVD", (dsc, A.qmv_desc(*off["w1"], Mi, K, xa[t], h1[t], reuse=2, blk=128))))
        items.append(("QMVD", (dsc + 12, A.qmv_desc(*off["w3"], Mi, K, xa[t], h3[t], reuse=3, blk=128))))
        img.cmds = []
        situ_cmds(img, h1[t], h3[t], Mi, b, lb)
        items += [("VPUD", c) for c in img.cmds]
        items.append(("QMVD", (dsc + 24, A.qmv_desc(*off["w2"], K, Mi, h1[t], ya[t], reuse=2, blk=128))))
        dsc += 36
    assert dsc < 1 << 16 and all(a > dsc for a in xa)
    img.cmds = []
    r = R.run(img, ext=epath, prog_extra=items)
    y = np.array([img.get(a, K) for a in ya])
    # float64 from the checkpoint dequantisation
    D = {w: A.mx_dequant(*W[w]).astype(np.float64) for w in W}
    x64 = lat.astype(np.float64)
    y64 = situ64(x64 @ D["w1"].T, x64 @ D["w3"].T, b, lb) @ D["w2"].T
    r.update(expert=int(z[p + "e"]), tokens=T, M_inter=Mi, K=K, rel_vs_cpu_void=rel(y, z[p + "h"]),
             rel_vs_float64=rel(y, y64), cpu_void_rel_vs_float64=rel(z[p + "h"], y64),
             weight_bytes_streamed_per_token=int(sum(len(A.mx_device_image(*W[w])[0]) + len(A.mx_device_image(*W[w])[1])
                                                     for w in W)))
    return r


def main(npz, out):
    z = np.load(npz)
    R = Runner()
    res = dict(label="HDL-SIM (Verilator): non-matmul parts of REAL Kimi K3.1 layers 0-1 (+ real MXFP4 experts) on "
                     "rtl/vz_engine2.sv (VPUD / QMVD); cycles only; testbench memory latency 0",
               source=os.path.basename(npz), engine=dict(AW=AW, L=L, DMAX=DMAX, IAW=IAW, QACT_AW=QACT_AW, QMX=1),
               build_seconds=R.build_s, stages={})
    S = res["stages"]

    def save():
        with open(out, "w") as f:
            json.dump(res, f, indent=1)

    l = 0
    eps = 1e-5
    t0 = time.time()
    conv, S["kda0.conv"] = st_conv(R, z, l); print("conv", S["kda0.conv"], flush=True); save()
    q, k, S["kda0.l2norm"] = st_l2norm(R, z, l, conv); print("l2norm", S["kda0.l2norm"], flush=True); save()
    g, beta, S["kda0.gate"] = st_gate(R, z, l); print("gate", S["kda0.gate"], flush=True); save()
    pk = 96 * 128
    v = conv[:, 2 * pk:]
    o, Sst, S["kda0.delta"] = st_delta(R, z, l, q, k, v, g, beta)
    o64s, S64s = delta64(q, k, v, g, beta.astype(np.float64))       # float64 on the same (HDL) inputs
    S["kda0.delta"].update(rel_vs_float64_same_input=rel(o, o64s), state_rel_vs_float64_same_input=rel(Sst, S64s),
                           rel_vs_cpu_void=rel(o, z["kda0.o"]), state_rel_vs_cpu_void=rel(Sst, z["kda0.S_out"]))
    print("delta", S["kda0.delta"], flush=True); save()
    y, S["kda0.onorm"] = st_onorm(R, z, l, o, eps)
    S["kda0.onorm"].update(rel_vs_float64_same_input=rel(y, onorm64(o, z["kda0.og"], z["kda0.o_norm_w"], eps)))
    # end to end over the KDA core: float64 chain from the captured projections
    qkv = z["kda0.qkv"].astype(np.float64)
    cw = z["kda0.conv_w"].astype(np.float64)
    pad = np.vstack([np.zeros((3, qkv.shape[1])), qkv])
    a64 = sum(cw[:, j] * pad[j:j + qkv.shape[0]] for j in range(4))
    c64 = a64 * sig(a64)
    T = qkv.shape[0]

    def l2(x):
        x = x.reshape(T, 96, 128)
        return (x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)).reshape(T, pk)
    q64, k64, v64 = l2(c64[:, :pk]) * 128 ** -0.5, l2(c64[:, pk:2 * pk]), c64[:, 2 * pk:]
    zz = z["kda0.gin"].astype(np.float64) + z["kda0.dt_bias"]
    g64 = -5.0 * sig(np.repeat(np.exp(z["kda0.A_log"].astype(np.float64)), 128) * zz)
    o64, _ = delta64(q64, k64, v64, g64, sig(z["kda0.beta_logit"].astype(np.float64)))
    y64 = onorm64(o64, z["kda0.og"], z["kda0.o_norm_w"], eps)
    res["kda0_core_end_to_end"] = dict(rel_hdl_vs_float64=rel(y, y64), rel_hdl_vs_cpu_void=rel(y, z["kda0.o_normed"]),
                                       rel_cpu_void_vs_float64=rel(z["kda0.o_normed"], y64),
                                       cycles=int(sum(S[s]["cycles"] for s in S if s.startswith("kda0."))),
                                       seconds_wall=round(time.time() - t0, 1))
    print("KDA core", res["kda0_core_end_to_end"], flush=True); save()
    S["situ.layer0_dense"] = st_situ(R, z); print("situ", S["situ.layer0_dense"], flush=True); save()
    for i in range(4):
        if f"attnres{i}.out" in z:
            S[f"attn_res.call{i}"] = st_attn_res(R, z, i); print("attnres", i, S[f"attn_res.call{i}"], flush=True); save()
    for i in range(2):
        if f"moe.e{i}.h" in z:
            S[f"expert{i}"] = st_expert(R, z, i); print("expert", i, S[f"expert{i}"], flush=True); save()
    res["all_memory_bit_exact_vs_model"] = all(v["memory_bit_exact_vs_model"] for v in S.values())
    save()
    print(json.dumps({k: v for k, v in res.items() if k != "stages"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
