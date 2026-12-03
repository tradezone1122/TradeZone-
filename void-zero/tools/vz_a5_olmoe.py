#!/usr/bin/env python3
"""A5: one complete OLMoE-1B-7B decoder layer (layer 3, real q4aw weights, all 64 experts in external memory) executed by
the VZX-H v2 engine (rtl/vz_engine2.sv) in HDL simulation (Verilator; Icarus is ~150x slower for this size), position by position (decode), with the KV
cache of the layer kept in the engine's data memory between positions.

Input of position t = the C runtime's residual stream after layers 0..2 (VOID LANG entry olmoe_h3, C engine).
Compared against:
  (a) tools/vz_a5.py seq2_exec (bit-exact model of the device)      -> must be identical bit for bit;
  (b) the C runtime (VOID LANG entry olmoe_h4 = after layers 0..3)  -> numeric difference reported (not bit-exact:
      different summation orders, the VPU exp / rsqrt microcode, FMA contraction in the C build);
  (c) a float64 evaluation of the same algorithm (int8 activations, Q4 weights, exact softmax / rsqrt / silu).
Device program per position (one VZX-H v2 program, ~135 instructions):
  NORM -> QMVD q, k, v (v straight into the V cache) -> NORM q, k -> RoPE (VPU MUL / ADD with host cos / sin tables;
  k lands in the K cache) -> 16 x ATTD (one per head, KV cache stride 2048 words above 64 K) -> QMVD wo -> ADD ->
  NORM -> 4 x DMAD (router 64 x 2048 fp32 from external memory, first position only) -> VPUD MV (router logits) ->
  ROUTE (softmax, top-8, no renorm) -> 8 x (QMVD gate [expert index from ROUTE], QMVD up [re-used activations],
  VPU SILU_MUL, QMVD down) -> COMB -> ADD -> END
Usage: python3 tools/vz_a5_olmoe.py [T]          (results/a5/olmoe_layer.json; HDL-SIM, cycles, no frequency)
"""
import ctypes
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import vz_a5 as A  # noqa: E402
import vz_hdl as H  # noqa: E402
import vz_simd as S  # noqa: E402
import vz_vpu as V  # noqa: E402

VZM = "/home/user/models/vzm/olmoe-1b-7b-q4aw.vzm"
TOK = "/home/user/models/data/olmoe_en_wiki_eval.npy"
LAYER, D, HD, NH, E, TOPK, FF = 3, 2048, 128, 16, 64, 8, 1024
AW = 18
OUTD = os.path.join(ROOT, "results", "a5")

# ---------------------------------------------------------------- data memory map (words)
EPS, INVD, ONE, SCA, NSCR = 1, 2, 3, 4, 8
X, XN, Q, K, T1, T2, ATT, O, H1, HN = (0x100 + i * 0x800 for i in range(10))
LOG, RSCR, RW, RID = 0x5100, 0x5140, 0x5200, 0x5210
G_, U_, HH = 0x5300, 0x5700, 0x5B00
Y, CMB, XO = 0x6000, 0xA000, 0xA800
CT, ST, NST, ASCR = 0xB000, 0xB800, 0xB840, 0xB900
NW_ATT, NW_Q, NW_K, NW_FFN = 0xC000, 0xC800, 0xD000, 0xD800
DESC = 0xE000
KC, VC, RT = 0x10000, 0x18000, 0x20000
MAXPOS = 16


def c_entries():
    src = open(os.path.join(ROOT, "lang", "olmoe.void")).read().split("// M5 entry")[0]
    src = src.replace("olmoe-1b-7b-q4.vzm", os.path.basename(VZM))
    for name, n in (("olmoe_h3", LAYER), ("olmoe_h4", LAYER + 1)):
        src += (f"\nentry {name}(tokens: tensor<i32, [T]>) -> tensor<f32, [T, d]> exact {{\n"
                f"    let x = embed(tok_embd, tokens);\n    for l in 0 .. {n} {{\n"
                "        x = x + attention_block(x, l);\n        x = x + moe(x, l);\n    }\n    return x;\n}\n")
    return src


def run_c(tokens):
    import vz_lib
    from voidc.voidc import compile_source
    src = c_entries()
    out = {}
    m = vz_lib.Model(VZM)
    for name in ("olmoe_h3", "olmoe_h4"):
        p = os.path.join(OUTD, f"{name}.vzx")
        compile_source(src, p, entry=name)
        rt = vz_lib.Runtime(p, m, max_t=64, max_seq=64)
        out[name] = rt.run(tokens, pos=0, out_all=True).copy()
        del rt
    return out["olmoe_h3"], out["olmoe_h4"]


def tensors():
    import vz_import as I
    _, ents = I.read_vzm(VZM)
    by = {e["name"]: e for e in ents}

    def raw(name):
        e = by[name]
        with open(VZM, "rb") as f:
            f.seek(e["offset"])
            return e["dtype"], f.read(e["nbytes"]), e["shape"]
    return raw


def build_ext(raw, path):
    """external image: wq wk wv wo, experts (gate codes x64, up codes x64, down codes x64, then metas), router fp32"""
    img = A.ExtImage()
    off, mats = {}, {}
    p = f"blk.{LAYER}."
    for w in ("wq", "wk", "wv", "wo"):
        _, blob, (M, Kd) = raw(p + w)
        c, m, s, mn, codes = A.q4_device_image(blob, M, Kd)
        off[w] = (img.add(c), img.add(m))
        mats[w] = (codes, s, mn)
    for w, (M, Kd) in (("w_gate", (FF, D)), ("w_up", (FF, D)), ("w_down", (D, FF))):
        cs, ms = [], []
        for e in range(E):
            _, blob, _ = raw(p + f"exp.{e}.{w}")
            c, m, s, mn, codes = A.q4_device_image(blob, M, Kd)
            cs.append(img.add(c))
            mats[(w, e)] = (codes, s, mn)
            ms.append(m)
        mo = [img.add(m) for m in ms]
        assert len(set(np.diff(cs))) == 1 and len(set(np.diff(mo))) == 1
        off[w] = (cs[0], mo[0], cs[1] - cs[0], mo[1] - mo[0])
    _, rb, _ = raw(p + "router")
    off["router"] = img.add(rb)
    img.write(path)
    return off, mats


def rope_tables(pos):
    lm = ctypes.CDLL("libm.so.6")
    lm.cosf.restype = lm.sinf.restype = ctypes.c_float
    lm.cosf.argtypes = lm.sinf.argtypes = [ctypes.c_float]
    half = HD // 2
    c = np.zeros(half, np.float32)
    s = np.zeros(half, np.float32)
    for i in range(half):
        inv = np.float32(1.0 / pow(10000.0, (2 * i) / HD))
        ang = np.float32(np.float32(pos) * inv)
        c[i], s[i] = lm.cosf(float(ang)), lm.sinf(float(ang))
    return c, s


def program(t, off, first):
    """VZX-H v2 program and its descriptors for position t. Returns (prog, {address: words})."""
    P, dsc = [], {}
    nxt = [DESC]

    def desc(words):
        a = nxt[0]
        dsc[a] = [int(w) & 0xFFFFFFFF for w in words]
        nxt[0] += 12
        return a

    VOP = V.VOP
    P.append(A.h2_ins("NORM", ln=D, a=X, b=NW_ATT, d=XN, s=EPS, x0=INVD, x1=NSCR))
    for w, y in (("wq", Q), ("wk", K), ("wv", VC + t * D)):
        P.append(A.h2_ins("QMVD", a=desc(A.qmv_desc(off[w][0], off[w][1], D, D, XN, y, blk=D))))
    P.append(A.h2_ins("NORM", ln=D, a=Q, b=NW_Q, d=Q, s=EPS, x0=INVD, x1=NSCR))
    P.append(A.h2_ins("NORM", ln=D, a=K, b=NW_K, d=K, s=EPS, x0=INVD, x1=NSCR))
    for src, dst in ((Q, Q), (K, KC + t * D)):                    # RoPE (NeoX): T1 = x * [c c], T2 = [-s*b, s*a]
        P.append(A.h2_ins("VPU", sub=VOP["MUL"], ln=D, a=src, b=CT, d=T1))
        for h in range(NH):
            b = src + h * HD
            P.append(A.h2_ins("VPU", sub=VOP["MUL"], ln=HD // 2, a=b + HD // 2, b=NST, d=T2 + h * HD))
            P.append(A.h2_ins("VPU", sub=VOP["MUL"], ln=HD // 2, a=b, b=ST, d=T2 + h * HD + HD // 2))
        if dst < 0x10000:
            P.append(A.h2_ins("VPU", sub=VOP["ADD"], ln=D, a=T1, b=T2, d=dst))
        else:
            P.append(A.h2_ins("VPUD", a=desc([VOP["ADD"], D, T1, T2, dst, 0, 0, 0])))
    for h in range(NH):
        P.append(A.h2_ins("ATTD", a=desc([Q + h * HD, KC + h * HD, VC + h * HD, t + 1, HD, ATT + h * HD, SCA, ASCR, 1,
                                          D, 0, 0])))
    P.append(A.h2_ins("QMVD", a=desc(A.qmv_desc(off["wo"][0], off["wo"][1], D, D, ATT, O, blk=D))))
    P.append(A.h2_ins("VPU", sub=VOP["ADD"], ln=D, a=X, b=O, d=H1))
    P.append(A.h2_ins("NORM", ln=D, a=H1, b=NW_FFN, d=HN, s=EPS, x0=INVD, x1=NSCR))
    if first:                                                     # router weights: 4 DMA descriptors of 32 K words
        for i in range(4):
            P.append(A.h2_ins("DMAD", a=desc([0, off["router"] + i * 32768 * 4, RT + i * 32768, 32768])))
    P.append(A.h2_ins("VPUD", a=desc([S.OP_MV, D, HN, RT, LOG, ONE, E, D])))
    P.append(A.h2_ins("ROUTE", sub=TOPK | (1 << 7), ln=E, a=LOG, b=0, d=RW, s=ONE, x0=RID, x1=RSCR))
    gc, gm, gcs, gms = off["w_gate"]
    uc, um, ucs, ums = off["w_up"]
    dc, dm, dcs, dms = off["w_down"]
    for j in range(TOPK):
        P.append(A.h2_ins("QMVD", a=desc(A.qmv_desc(gc, gm, FF, D, HN, G_, idx=RID + j, cstride=gcs, mstride=gms, blk=FF))))
        P.append(A.h2_ins("QMVD", a=desc(A.qmv_desc(uc, um, FF, D, HN, U_, idx=RID + j, cstride=ucs, mstride=ums, reuse=1,
                                                    blk=FF))))
        P.append(A.h2_ins("VPU", sub=VOP["SILU_MUL"], ln=FF, a=G_, b=U_, d=HH))
        P.append(A.h2_ins("QMVD", a=desc(A.qmv_desc(dc, dm, D, FF, HH, Y + j * D, idx=RID + j, cstride=dcs, mstride=dms,
                                                    blk=D))))
    P.append(A.h2_ins("COMB", sub=TOPK, ln=D, a=Y, b=RW, d=CMB))
    P.append(A.h2_ins("VPU", sub=VOP["ADD"], ln=D, a=H1, b=CMB, d=XO))
    P.append(A.h2_ins("END"))
    assert nxt[0] <= 0x10000 and len(P) <= 512
    return P, dsc


def f64_layer(x, t, Kc, Vc, mats, raw, nw):
    """float64 evaluation of the same algorithm (int8 activations as the device / C, exact transcendental functions).
    Kc / Vc: lists of float64 K / V rows of earlier positions (appended here)."""
    def qmv(name, xv):
        codes, s, m = mats[name]
        xq, sx, xs = H.quant_act(np.asarray(xv, np.float32))
        G = codes.shape[1]
        dots = np.einsum("rgk,gk->rg", codes.astype(np.float64), xq.reshape(G, 64).astype(np.float64))
        return (dots * s * np.float64(sx)).sum(1) + (m * np.asarray(xs, np.float64)).sum(1)

    def rms(v, w):
        return v / np.sqrt((v * v).mean() + 1e-5) * w

    xn = rms(x, nw["attn_norm"])
    q = rms(qmv("wq", xn), nw["q_norm"])
    k = rms(qmv("wk", xn), nw["k_norm"])
    v = qmv("wv", xn)
    half = HD // 2
    ang = t / np.power(10000.0, np.arange(half) * 2 / HD)
    c, s = np.cos(ang), np.sin(ang)
    for z in (q, k):
        zz = z.reshape(NH, HD)
        a, b = zz[:, :half].copy(), zz[:, half:].copy()
        zz[:, :half], zz[:, half:] = a * c - b * s, b * c + a * s
    Kc.append(k)
    Vc.append(v)
    Km, Vm = np.array(Kc).reshape(-1, NH, HD), np.array(Vc).reshape(-1, NH, HD)
    att = np.zeros(D)
    for h in range(NH):
        sc = Km[:, h] @ q[h * HD:(h + 1) * HD] / np.sqrt(HD)
        p = np.exp(sc - sc.max())
        p /= p.sum()
        att[h * HD:(h + 1) * HD] = p @ Vm[:, h]
    h1 = x + qmv("wo", att)
    hn = rms(h1, nw["ffn_norm"])
    lg = nw["router"] @ hn
    pr = np.exp(lg - lg.max())
    pr /= pr.sum()
    ids = list(np.argsort(-pr, kind="stable")[:TOPK])
    out = np.zeros(D)
    for e in ids:
        g = qmv(("w_gate", e), hn)
        u = qmv(("w_up", e), hn)
        hh = g / (1 + np.exp(-g)) * u
        out += pr[e] * qmv(("w_down", e), hh)
    return h1 + out, ids, pr[ids]


def main(T=3):
    os.makedirs(OUTD, exist_ok=True)
    log = open(os.path.join(OUTD, "olmoe_layer.log"), "a")

    def say(*a):
        s = " ".join(str(v) for v in a)
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    say(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} OLMoE layer {LAYER} on rtl/vz_engine2.sv, T={T}")
    tokens = np.load(TOK)[:T].astype(np.int32)
    h3, h4 = run_c(tokens)
    say("C runtime h3/h4:", h3.shape, h4.shape)
    raw = tensors()
    ext = os.path.join(A.tempfile.mkdtemp(prefix="olmoe_ext_"), "ext.bin")
    t0 = time.time()
    off, mats = build_ext(raw, ext)
    extb = A.read_bytes(ext)
    say(f"external image {len(extb) / 2**20:.1f} MiB built in {time.time() - t0:.1f}s")
    nw = {k: np.frombuffer(raw(f"blk.{LAYER}.{k}")[1], np.float32).astype(np.float64)
          for k in ("attn_norm", "q_norm", "k_norm", "ffn_norm")}
    nw["router"] = np.frombuffer(raw(f"blk.{LAYER}.router")[1], np.float32).reshape(E, D).astype(np.float64)
    N = 1 << AW
    mem = np.zeros(N, np.uint32)
    mem[EPS], mem[INVD], mem[ONE] = np.float32(1e-5).view(np.uint32), np.float32(1.0 / D).view(np.uint32), \
        np.float32(1.0).view(np.uint32)
    mem[SCA] = np.float32(1.0 / np.sqrt(HD)).view(np.uint32)
    for k, a in (("attn_norm", NW_ATT), ("q_norm", NW_Q), ("k_norm", NW_K), ("ffn_norm", NW_FFN)):
        mem[a:a + D] = np.frombuffer(raw(f"blk.{LAYER}.{k}")[1], np.uint32)
    exe = A.compile_engine2(AW, 16, 2048)
    ref = mem.copy()
    Kc, Vc = [], []
    rows = []
    for t in range(T):
        c, s = rope_tables(t)
        x = h3[t].astype(np.float32)
        for m_ in (mem, ref):
            m_[X:X + D] = x.view(np.uint32)
            m_[CT:CT + D] = np.tile(np.concatenate([c, c]), NH).view(np.uint32)
            m_[ST:ST + HD // 2] = s.view(np.uint32)
            m_[NST:NST + HD // 2] = (-s).view(np.uint32)
        prog, dsc = program(t, off, t == 0)
        for a, w in dsc.items():
            mem[a:a + len(w)] = w
            ref[a:a + len(w)] = w
        t0 = time.time()
        ms = A.seq2_exec(ref, prog, extb, L=16, DMAX=2048)
        tm = time.time() - t0
        t0 = time.time()
        out, st, wr, so = A.run_tb_engine2(mem, prog, ext, AW=AW, L=16, DMAX=2048, exe=exe)
        th = time.time() - t0
        bit = bool((out == ref).all())
        dev = out[XO:XO + D].view(np.float32).astype(np.float64)
        f64, ids64, w64 = f64_layer(x.astype(np.float64), t, Kc, Vc, mats, raw, nw)
        cr = h4[t].astype(np.float64)
        ids = [int(v) for v in out[RID:RID + TOPK]]
        wts = out[RW:RW + TOPK].view(np.float32).tolist()

        def rel(a, b):
            return float(np.abs(a - b).max() / np.abs(b).max())
        row = dict(pos=t, n_kv=t + 1, instructions=len(prog), status=st, model_err=ms["err"],
                   bit_exact_vs_model=bit, vpu_cycles_match=st["vpu_cycles"] == ms["vpu_cycles"],
                   weight_bytes_streamed=ms["qmv_bytes"], device_ids=ids, f64_ids=[int(v) for v in ids64],
                   device_weights=wts, f64_weights=[float(v) for v in w64],
                   rel_dev_vs_c=rel(dev, cr), rel_dev_vs_f64=rel(dev, f64), rel_c_vs_f64=rel(cr, f64),
                   max_abs_dev_vs_c=float(np.abs(dev - cr).max()), sim_seconds=round(th, 1), model_seconds=round(tm, 1))
        say(json.dumps(row))
        rows.append(row)
        mem = out.copy()
    res = dict(label="HDL-SIM (Verilator 5.020, rtl/vz_engine2.sv); cycles only, no clock frequency, not hardware",
               model=os.path.basename(VZM), layer=LAYER, tokens=[int(v) for v in tokens], ext_image_bytes=len(extb),
               positions=rows)
    with open(os.path.join(OUTD, "olmoe_layer.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
