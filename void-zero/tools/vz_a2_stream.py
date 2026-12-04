"""VOID ZERO A2: attention with K/V streamed from external memory (online softmax), as a VZX-H v2 program for
rtl/vz_engine2.sv. K and V of one head live in the AXI image (the DMA port); the engine keeps only one chunk of C
positions of K and of V in its data memory at a time, so the context length is not limited by the data memory.

Per chunk c (C positions; the last chunk may be shorter):
    DMAD   K[c] -> Kbuf,  V[c] -> Vbuf                         (external -> data memory)
    MV     s[j]  = (q . Kbuf[j]) * scale                        j < Cc     (VPUD op 16)
    MAX    mc    = max_j s[j]
    MAX    mn    = max(m, mc)                                   (the running max m and mc are adjacent words)
    SUBS   s     = s - mn ;  EXP p = e^s ;  SUM lc = sum_j p[j]
    SUBS   t     = m - mn ;  EXP alpha = e^t
    AXPY   l     = l * alpha + lc
    VM     tmp   = sum_j p[j] * Vbuf[j]                         (VPUD op 17)
    AXPY   acc   = acc * alpha + tmp
    MAX    m     = mn                                            (copy: MAX over one word)
then RECIP r = 1 / l ; SCALE out = acc * r ; END.
State carried between chunks: m (running max), l (running sum), acc (D running output). Initial m = -3e38 (the VPU's
NEG_INF_ISH), l = 0, acc = 0 (the first alpha = e^(-87 clamp) multiplies zeros).

Every step is an existing engine2 command (no new hardware): the result is bit-exact against the device model
(tools/vz_a5.py seq2_exec), and differs from a one-pass (resident) softmax only by the rescaling order (float32
rounding), measured against a float64 reference in tests/test_rtl_a2_stream.py.
"""
import numpy as np

import vz_a5 as A
import vz_vpu as V

OP = V.VOP
MV, VM = 16, 17


def f32w(x):
    return np.asarray(x, np.float32).view(np.uint32)


def build(n, D, C, ext_k, ext_v, desc=64, q=4096, scr=4400, sbuf=4608, acc=8192 - 512, kbuf=8192):
    """Returns (program words, {address: words} data to place, layout dict).
    ext_k / ext_v: byte offsets of K [n, D] and V [n, D] (float32, row-major) in the DMA image.
    Data memory words used: kbuf + 2 * C * D."""
    assert D <= 2048 and C * D <= 0xFFFF
    vbuf = kbuf + C * D
    assert (kbuf & 0xFFFF) + C * D <= 0x10000 and (vbuf & 0xFFFF) + C * D <= 0x10000, "DMA range crosses 64K words"
    MO, MC, MN, T, AL, LC, LL, SC = range(scr, scr + 8)          # scalars; MO, MC adjacent (MAX over 2)
    tmp, out = acc + D, acc + 2 * D
    data = {MO: f32w([-3.0e38]), LL: f32w([0.0]), acc: f32w(np.zeros(D))}
    prog, dw = [], {}
    nd = [desc]

    def vpud(op, ln, a=0, b=0, d=0, s=0, rows=0, stride=0):
        key = (op, ln, a, b, d, s, rows, stride)
        if key not in dw:                                          # chunk-invariant descriptors are shared
            dw[key] = nd[0]
            data[nd[0]] = np.array([op, ln, a, b, d, s, rows, stride], np.uint32)
            nd[0] += 8
        prog.append(A.h2_ins("VPUD", a=dw[key]))

    def dmad(ext, loc, cnt):
        data[nd[0]] = np.array([0, ext, loc, cnt, 0, 0, 0, 0], np.uint32)
        prog.append(A.h2_ins("DMAD", a=nd[0]))
        nd[0] += 8

    for c0 in range(0, n, C):
        Cc = min(C, n - c0)
        dmad(ext_k + 4 * c0 * D, kbuf, Cc * D)
        dmad(ext_v + 4 * c0 * D, vbuf, Cc * D)
        vpud(MV, D, a=q, b=kbuf, d=sbuf, s=SC, rows=Cc, stride=D)
        vpud(OP["MAX"], Cc, a=sbuf, d=MC)
        vpud(OP["MAX"], 2, a=MO, d=MN)
        vpud(OP["SUBS"], Cc, a=sbuf, d=sbuf, s=MN)
        vpud(OP["EXP"], Cc, a=sbuf, d=sbuf)
        vpud(OP["SUM"], Cc, a=sbuf, d=LC)
        vpud(OP["SUBS"], 1, a=MO, d=T, s=MN)
        vpud(OP["EXP"], 1, a=T, d=AL)
        vpud(OP["AXPY"], 1, a=LL, b=LC, d=LL, s=AL)
        vpud(VM, D, a=sbuf, b=vbuf, d=tmp, rows=Cc, stride=D)
        vpud(OP["AXPY"], D, a=acc, b=tmp, d=acc, s=AL)
        vpud(OP["MAX"], 1, a=MN, d=MO)
    vpud(OP["RECIP"], 1, a=LL, d=T)
    vpud(OP["SCALE"], D, a=acc, d=out, s=T)
    prog.append(A.h2_ins("END"))
    assert nd[0] <= q, "descriptors overlap q"
    lay = dict(q=q, scale=SC, out=out, kbuf=kbuf, vbuf=vbuf, words_used=vbuf + C * D, descriptors=len(dw),
               dma_descriptors=2 * -(-n // C))
    return prog, data, lay
