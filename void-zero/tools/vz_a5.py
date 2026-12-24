#!/usr/bin/env python3
"""VOID ZERO A5: models and harness for the QMV unit (rtl/vz_qmv_unit.sv) and the VZX-H v2 engine (rtl/vz_engine2.sv).

QMV model = src/vz_qgemm.c quant_act (tools/vz_hdl.py quant_act, exact) + the tile epilogue (tools/vz_hdl.py
epilogue_ref, bit-exact with rtl/vz_tile.sv EPI = 1 and src/vz_fpga.c). Device weight image ("repacked once at load",
like the FPGA backend): codes [M][G][32 B], meta [M][G] (f16 scale | f16 min << 16).
Every number here is an HDL-SIMULATION reference; nothing is hardware.
"""
import atexit
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vz_hdl as H  # noqa: E402
import vz_vpu as V  # noqa: E402

RTL = os.path.join(os.path.dirname(HERE), "rtl")
GROUP = 64


def q4_device_image(blob, M, K):
    """VZM Q4G64 blob -> (codes bytes [M*G*32], meta bytes [M*G*4], s (M, G) f32, m (M, G) f32, codes (M, G, 64))"""
    packed, codes, s, m = H.q4_unpack(blob, M, K)
    meta = (s.astype(np.float16).view(np.uint16).astype(np.uint32) |
            (m.astype(np.float16).view(np.uint16).astype(np.uint32) << 16))
    return np.ascontiguousarray(packed).tobytes(), meta.astype("<u4").tobytes(), s, m, codes


def qmv_model(codes, s, m, x):
    """bit-exact y of the QMV unit: quantise x exactly like the C runtime, integer dots, tile epilogue"""
    M, G, _ = codes.shape
    xq, sx, xs = H.quant_act(x)
    dots = np.einsum("rgk,gk->rg", codes.astype(np.int64), xq.reshape(G, GROUP).astype(np.int64))
    return H.epilogue_ref(dots, s, m, sx, xs).astype(np.float32)


class ExtImage:
    """builds the external (AXI) memory image: 4 KB-aligned regions"""
    def __init__(self, align=4096):
        self.parts, self.size, self.align = [], 0, align

    def add(self, b, align=None):
        align = align or self.align
        off = -(-self.size // align) * align
        if off > self.size:
            self.parts.append(b"\0" * (off - self.size))
        self.parts.append(bytes(b))
        self.size = off + len(b)
        return off

    def write(self, path):
        with open(path, "wb") as f:
            for p in self.parts:
                f.write(p)
            f.write(b"\0" * 64)


def qmv_desc(codes, meta, M, K, x, y, idx=0xFFFFFFFF, cstride=0, mstride=0, reuse=0, blk=None):
    return [codes, meta, M, K, x, y, idx, cstride, mstride, reuse, blk if blk is not None else min(M, 2048)]


def _compile(srcs, tb, tmp, params=None):
    exe = os.path.join(tmp, "sim.vvp")
    P = [f"-P{tb[:-3]}.{k}={v}" for k, v in (params or {}).items()]
    subprocess.run(["iverilog", "-g2012", "-I", RTL, "-o", exe] + P + [os.path.join(RTL, s) for s in srcs] +
                   [os.path.join(RTL, "tb", tb)], check=True, capture_output=True, text=True)
    return exe


QMV_SRCS = ["vz_tile.sv", "vz_epi_lane.sv", "vz_epi_pipe.sv", "vz_epi_prod.sv", "vz_fadd_pipe.sv", "vz_qmv_lane.sv", "vz_mx_lane.sv",
            "vz_qmv_unit.sv", "tb/axi_mem_file.sv"]


def run_tb_qmv(mem, descs, ext_path, gap=0):
    """mem: 65536-word data memory image; descs: word addresses of descriptors already in mem.
    Returns (memory after, [dict(err, cycles, beats, max_outstanding, tile_cycles)], stdout)"""
    tmp = tempfile.mkdtemp(prefix="qmvu_")
    V._wmem(os.path.join(tmp, "mem.hex"), mem)
    exe = _compile(QMV_SRCS, "tb_qmv_unit.sv", tmp)
    args = ["vvp", "-n", exe, f"+MEM={tmp}/mem.hex", f"+OUT={tmp}/out.hex", f"+EXT={ext_path}", f"+GAP={gap}",
            f"+NDESC={len(descs)}"] + [f"+D{i}={d}" for i, d in enumerate(descs)]
    p = subprocess.run(args, capture_output=True, text=True, timeout=7200)
    res = [{k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", ln)} for ln in p.stdout.splitlines() if ln.startswith("QMV ")]
    return V._rmem(os.path.join(tmp, "out.hex")), res, p.stdout


# ------------------------------------------------------------------ device weight image -> matrices (model side)
def qmv_from_ext(ext, cb, mb, M, K):
    """codes (M, G, 64) int, s, m (M, G) f32 from the external image (device layout, see q4_device_image)"""
    G = K // GROUP
    raw = np.frombuffer(ext, np.uint8, M * G * 32, cb).reshape(M, G, 32)
    codes = np.concatenate([raw & 15, raw >> 4], axis=2).astype(np.int64)
    meta = np.frombuffer(ext, "<u4", M * G, mb).reshape(M, G)
    s = (meta & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
    m = (meta >> 16).astype(np.uint16).view(np.float16).astype(np.float32)
    return codes, s, m


# ------------------------------------------------------------------ MXFP4 (Kimi K3.1 experts; rtl/vz_tile.sv MXF, OP_QMVX)
E2M1_X2 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.int64)   # 2 * e2m1(code)


def mx_device_image(packed, scales):
    """checkpoint MXFP4 (packed [M][K/2] u8, element 2i = low nibble; scales [M][K/32] u8 E8M0) -> device image:
    codes [M][G][32 B] with byte j = code j | code j+32 << 4 (block 0 = low nibbles), meta [M][G] u32 = e0 | e1 << 8"""
    packed = np.asarray(packed, np.uint8)
    M, K = packed.shape[0], packed.shape[1] * 2
    G = K // GROUP
    el = np.empty((M, K), np.uint8)
    el[:, 0::2], el[:, 1::2] = packed & 15, packed >> 4
    el = el.reshape(M, G, 64)
    codes = (el[:, :, :32] | (el[:, :, 32:] << 4)).astype(np.uint8)
    sc = np.asarray(scales, np.uint8).reshape(M, G, 2).astype(np.uint32)
    meta = sc[:, :, 0] | (sc[:, :, 1] << 8)
    return np.ascontiguousarray(codes).tobytes(), meta.astype("<u4").tobytes()


def mx_from_ext(ext, cb, mb, M, K):
    G = K // GROUP
    raw = np.frombuffer(ext, np.uint8, M * G * 32, cb).reshape(M, G, 32)
    codes = np.concatenate([raw & 15, raw >> 4], axis=2).astype(np.int64)
    meta = np.frombuffer(ext, "<u4", M * G, mb).reshape(M, G)
    return codes, (meta & 0xFF).astype(np.int64), ((meta >> 8) & 0xFF).astype(np.int64)


def _p2(e):
    """2^(e - 128) as rtl/vz_epi_lane.sv builds it from the exponent bits (e <= 1 -> 0)"""
    b = np.where(e <= 1, 0, (e - 1) << 23).astype(np.uint32)
    return b.view(np.float32)


_QNAN = np.uint32(0x7FC00000).view(np.float32)


def _rmul(a, b):
    """rtl/vz_fp32.svh fp_mul incl. its special-value rule: an Inf / NaN input gives NaN (overflow gives +-Inf)"""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return np.where(np.isfinite(a) & np.isfinite(b), H.fp_mul(a, b), _QNAN).astype(np.float32)


def _radd(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return np.where(np.isfinite(a) & np.isfinite(b), H.fp_add(a, b), _QNAN).astype(np.float32)


def mx_epilogue_ref(d0, d1, e0, e1, sx):
    """bit-exact rtl/vz_epi_lane.sv mx = 1: t_g = (f32(d0)*P(e0) + f32(d1)*P(e1)) * sx_g, acc sequential, y = acc + 0"""
    rows, groups = d0.shape
    with np.errstate(over="ignore", invalid="ignore"):
        d = _radd(_rmul(d0.astype(np.float32), _p2(e0)), _rmul(d1.astype(np.float32), _p2(e1)))
        t = _rmul(d, np.broadcast_to(sx[None, :groups], (rows, groups)))
        acc = t[:, 0].copy()
        off = np.zeros(rows, np.float32)
        for g in range(1, groups):
            acc = _radd(acc, t[:, g])
            off = _radd(off, np.zeros(rows, np.float32))
        y = _radd(acc, off)
    return np.where(np.isnan(y), _QNAN, y)                                      # canonical +qNaN as the RTL


def mx_model(codes, e0, e1, x):
    """bit-exact y of a QMVD with MXFP4 weights (flags bit 1): same int8 activation quantisation as Q4"""
    M, G, _ = codes.shape
    xq, sx, xs = H.quant_act(x)
    v = E2M1_X2[codes]
    a = xq.reshape(G, GROUP).astype(np.int64)
    d0 = np.einsum("rgk,gk->rg", v[:, :, :32], a[:, :32])
    d1 = np.einsum("rgk,gk->rg", v[:, :, 32:], a[:, 32:])
    return mx_epilogue_ref(d0, d1, e0, e1, sx).astype(np.float32)


def bf16_q4_planes(w):
    """BF16 weights on the existing Q4G64 QMV hardware (no new RTL): per (row, 64-group) a power-of-two step
    s = 2^(e_max + P - 14) (e_max: exponent of the group's largest |w|; P: one power-of-two pre-scale per matrix,
    chosen so that every s <= 1), integer q = rint(w 2^P / s) in [-32640, 32640] (exact for every element whose
    exponent is >= e_max - 7, i.e. within 2^7 of the group maximum: BF16 has 8 significant bits), u = q + 32768 split
    into four 4-bit planes n_p, u = sum_p 16^p n_p. Plane p is an ordinary Q4G64 matrix with scale s 16^p and min
    (-32768 s for p = 0, else 0), all exact in f16 (s is a power of two in [2^-24, 1]; groups whose s would be < 2^-24
    use 2^-24 and lose low bits - counted). y = 2^-P sum_p QMV(plane p, x): 4 QMVD (x quantised once, reuse), 3 ADD,
    1 SCALE. w: float32 array holding BF16 values (or uint16 BF16 bits) [M][K], K % 64 == 0.
    Returns dict(planes=[(codes bytes, meta bytes)] * 4, post=2^-P, P, inexact (elements with q s != w 2^P),
    clamped_groups, q, s)."""
    w = np.asarray(w)
    if w.dtype == np.uint16:
        w = (w.astype(np.uint32) << 16).view(np.float32)
    w = np.asarray(w, np.float32)
    if not np.array_equal(w.view(np.uint32) & 0xFFFF, np.zeros(w.shape, np.uint32)):
        raise ValueError("weights are not BF16 values")
    if not np.isfinite(w).all():
        raise ValueError("non-finite BF16 weight")
    M, K = w.shape
    G = K // GROUP
    wg = w.astype(np.float64).reshape(M, G, GROUP)
    amax = np.abs(wg).max(-1)
    nz = amax > 0
    e = np.where(nz, np.frexp(np.where(nz, amax, 1.0))[1] - 1, -1000)
    P = int(14 - e[nz].max()) if nz.any() else 0
    se = np.where(nz, e + P - 14, -24)
    clamped = int((se < -24).sum())
    se = np.maximum(se, -24)
    s = np.ldexp(1.0, se)                                                   # [M][G], powers of two in [2^-24, 1]
    q = np.rint(wg * 2.0 ** P / s[:, :, None])
    assert np.abs(q).max() <= 32767
    inexact = int((q * s[:, :, None] != wg * 2.0 ** P).sum())
    u = (q + 32768).astype(np.uint32)
    planes = []
    for p in range(4):
        n = ((u >> (4 * p)) & 15).astype(np.uint8)
        codes = (n[:, :, :32] | (n[:, :, 32:] << 4)).astype(np.uint8)
        sp = (s * 16.0 ** p).astype(np.float16)
        mp = (-32768.0 * s if p == 0 else np.zeros_like(s)).astype(np.float16)
        assert np.array_equal(sp.astype(np.float64), s * 16.0 ** p) and np.array_equal(mp.astype(np.float64),
                                                                                       (-32768.0 * s) if p == 0 else 0 * s)
        meta = sp.view(np.uint16).astype(np.uint32) | (mp.view(np.uint16).astype(np.uint32) << 16)
        planes.append((np.ascontiguousarray(codes).tobytes(), meta.astype("<u4").tobytes()))
    return dict(planes=planes, post=float(2.0 ** -P), P=P, inexact=inexact, clamped_groups=clamped,
                q=q.reshape(M, K), s=s)


def bf16_program(mem, desc0, plane_offs, M, K, x, y, tmp, post_addr, blk=None, reuse_x=False):
    """VZX-H v2 instructions for y = W x with W given as four Q4 planes (bf16_q4_planes, images at plane_offs
    [(codes, meta)] * 4 in the external image): QMVD plane 0 -> y (x quantised, or reused when reuse_x),
    QMVD planes 1..3 -> tmp[p-1] (x reused), VPUD ADD y += tmp[p-1], VPUD SCALE y *= mem[post_addr] (= 2^-P, exact).
    Descriptors are written to mem at desc0 (12 words per QMVD, 8 per VPUD; must stay below 2^16)."""
    P, a = [], desc0
    for p, (co, mo) in enumerate(plane_offs):
        mem[a:a + 11] = np.array(qmv_desc(co, mo, M, K, x, y if p == 0 else tmp[p - 1],
                                          reuse=1 if (p or reuse_x) else 0, blk=blk), np.uint32)
        P.append(h2_ins("QMVD", a=a))
        a += 12
    for p in range(1, 4):
        mem[a:a + 8] = np.array([0, M, y, tmp[p - 1], y, 0, 0, 0], np.uint32)          # ADD
        P.append(h2_ins("VPUD", a=a))
        a += 8
    mem[a:a + 8] = np.array([2, M, y, 0, y, post_addr, 0, 0], np.uint32)               # SCALE
    P.append(h2_ins("VPUD", a=a))
    a += 8
    assert a < 1 << 16
    return P


def bf16_planes_dequant(d):
    """the weights the four planes represent (float64), for checks: q s 2^-P"""
    M, G = d["s"].shape
    return (d["q"].reshape(M, G, GROUP) * d["s"][:, :, None]).reshape(M, G * GROUP) * d["post"]


def mx_dequant(packed, scales):
    """float64 dequantised weights [M][K] (independent of the device layout)"""
    packed = np.asarray(packed, np.uint8)
    el = np.empty((packed.shape[0], packed.shape[1] * 2), np.int64)
    el[:, 0::2], el[:, 1::2] = packed & 15, packed >> 4
    sc = np.repeat(2.0 ** (np.asarray(scales, np.float64) - 127.0), 32, axis=1)
    return E2M1_X2[el] * 0.5 * sc


# ------------------------------------------------------------------ VZX-H v2 (rtl/vz_engine2.sv) program model
H2_OPS = dict(V.H_OPS, ATTD=6, QMVD=7, DMAD=8, VPUD=9, TOPKD=10)
QMV_LIMITS = dict(LANES=16, BANK_AW=12, ACT_AW=5, OUT_AW=8, WDW=256)


def h2_ins(op, sub=0, ln=0, a=0, b=0, d=0, s=0, x0=0, x1=0):
    return (H2_OPS[op] << 120) | (sub << 112) | (ln << 96) | (a << 80) | (b << 64) | (d << 48) | (s << 32) | (x0 << 16) | x1


class _QmvError(Exception):
    pass


def qmv_exec(mem, ext, da, state, lim=QMV_LIMITS):
    """one QMVD on the model memory: same checks and results as rtl/vz_qmv_unit.sv. Returns weight bytes fetched."""
    P = [int(v) for v in mem[da:da + 11]]
    cb, mb, M, K, x, y, idx, cst, mst, flags, blk = P
    LB = lim["LANES"].bit_length() - 1
    G = K >> 6
    if (M == 0 or K == 0 or K & 63 or G > (1 << lim["ACT_AW"]) or blk == 0 or blk & (lim["LANES"] - 1) or
            (blk >> LB) * G > (1 << lim["BANK_AW"]) or (blk >> LB) > (1 << lim["OUT_AW"]) or
            (flags & 2 and not lim.get("MXF", 0))):
        raise _QmvError(1)
    bb = lim.get("WDW", 256) // 8                      # bytes per weight-port beat; bases must be beat aligned
    if cb & (bb - 1) or mb & (bb - 1) or (idx != 0xFFFFFFFF and (cst & (bb - 1) or mst & (bb - 1))):
        raise _QmvError(2)                             # (strides too: rtl/vz_qmv_unit.sv, found by the formal proof)
    if idx != 0xFFFFFFFF:
        e = int(mem[idx])
        cb = (cb + e * cst) & 0xFFFFFFFF
        mb = (mb + e * mst) & 0xFFFFFFFF
    # AXI reads beyond the image answer DECERR (rtl/tb/axi_mem_file.sv); whole beats are read (blocks start beat aligned)
    if cb + -(-(M * G * 32) // bb) * bb > len(ext) or mb + -(-(M * G * 4) // bb) * bb > len(ext):
        raise _QmvError(3)
    if not flags & 1:
        state["x"] = mem[x:x + K].copy()
    if state.get("x") is None or len(state["x"]) != K:
        raise _QmvError(4)
    xf = state["x"].view(np.float32)
    if flags & 2:                                      # MXFP4 (rtl/vz_tile.sv OP_QMVX)
        codes, e0, e1 = mx_from_ext(ext, cb, mb, M, K)
        mem[y:y + M] = mx_model(codes, e0, e1, xf).view(np.uint32)
        return M * G * 36
    codes, s, m = qmv_from_ext(ext, cb, mb, M, K)
    mem[y:y + M] = qmv_model(codes, s, m, xf).view(np.uint32)
    return M * G * 36


def seq2_exec(mem, prog, ext, L=16, DMAX=2048, QACT_AW=5, dext=None, QWDW=256, MFS=0, VFP=0, DDW=32, QMX=0, QLIM=None,
              XU=1):
    """Model of rtl/vz_engine2.sv. mem: uint32 data memory (2^AW words, modified in place); prog: 128-bit words;
    ext: bytes of the external image file (as the AXI models see it). The SIMD semantics apply to every VPU command,
    including those issued by the ATT / ROUTE / COMB / NORM engines. Returns dict(err ('done' or code), qmv_err,
    dma_err, exec, vpu_cycles, dma_writes {byte address: word}, qmv_bytes).
    DDW: the DMA data width of the build (rtl/vz_dma_w.sv for DDW > 32 reads whole beats, so a read whose last beat
    extends beyond the image gets DECERR from the AXI model even if the requested words are inside it)."""
    import vz_simd as S
    N = len(mem)
    st = dict(vpu_cycles=0, dma_writes={}, qmv_bytes=0, qmv_err=0, dma_err=0)
    qstate = {}

    def vexec(m, op, n, a, b, d, s, rows=0, stride=0):
        S.simd_exec(m, op, n, a, b, d, s, L, rows, stride, DMAX)
        st["vpu_cycles"] += S.simd_cycles(op, n, L, rows, DMAX, FP=VFP)

    saved, saved_fsig = V.vpu_exec, V.MOE_FSIG
    V.vpu_exec = vexec
    V.MOE_FSIG = bool(MFS)
    try:
        for pc, w in enumerate(prog):
            f = V.h_fields(w)
            op = f["op"]
            st["exec"] = pc + 1
            if not XU and op in (2, 3, 4, 6, 10):     # VZP-1 build (rtl/vz_engine2.sv XU = 0): unit not built
                st["err"] = 9
                return st
            try:
                if op in (0, 1, 2, 3, 4, 5):
                    r, _ = V.seq_exec(mem, [w, 0])
                    if r != "done":
                        st["err"] = r
                        return st
                    if op == 0:
                        st["err"] = "done"
                        return st
                elif op == 6:
                    p = dict(zip(S.DESC, [int(v) for v in mem[f["a"]:f["a"] + 12]]))
                    if p["n"] == 0 or p["D"] == 0 or p["n"] > 0xFFFF or p["D"] > 0xFFFF or p["G"] > 256:
                        raise V.VpuError(10)
                    for c in S.attn2_cmds(p):
                        vexec(mem, *c)
                elif op == 7:
                    try:
                        st["qmv_bytes"] += qmv_exec(mem, ext, f["a"], qstate, dict(QMV_LIMITS, ACT_AW=QACT_AW, WDW=QWDW, MXF=QMX, **(QLIM or {})))
                    except _QmvError as e:
                        st["err"], st["qmv_err"] = 13, e.args[0]
                        return st
                elif op in (8, 9):
                    if f["a"] + 8 > N:
                        raise V.VpuError(15)
                    DP = [int(v) for v in mem[f["a"]:f["a"] + 8]]
                    if op == 9:
                        vexec(mem, DP[0] & 31, DP[1] & 0xFFFF, *DP[2:6], DP[6] & 0xFFFF, DP[7] & 0xFFFF)
                    else:
                        dr, ea, la, n = DP[0] & 1, DP[1], DP[2], DP[3]
                        if n == 0 or n > 0xFFFF or (la & 0xFFFF) + n > 0x10000 or la + n > N:
                            raise V.VpuError(14)
                        if DP[0] & 2:                                   # indexed row (rtl: DIX / DIX2)
                            if DP[4] >= N:
                                raise V.VpuError(15)
                            ea = (ea + int(mem[DP[4]]) * DP[5]) & 0xFFFFFFFF
                        de = 1 if ea & 3 else (6 if ea + 4 * n > 1 << 32 else 0)
                        dimg = ext if dext is None else dext            # DMA port image (own image if given)
                        nbt = DDW // 8                                  # beat bytes: whole beats are read
                        if not de and dr == 0 and -(-(ea + 4 * n) // nbt) * nbt > len(dimg):
                            de = 4                                      # DECERR from the AXI model
                        if de:
                            st["err"], st["dma_err"] = 14, de
                            return st
                        if dr == 0:
                            mem[la:la + n] = np.frombuffer(dimg, "<u4", n, ea)
                        else:
                            for i in range(n):
                                st["dma_writes"][ea + 4 * i] = int(mem[la + i])
                elif op == 10:
                    if f["a"] + 5 > N:
                        raise V.VpuError(15)
                    e = topk_exec(mem, f["a"])
                    if e:
                        raise V.VpuError(15 if e == 2 else 10)
                else:
                    raise V.VpuError(9)
            except V.VpuError as e:
                st["err"] = int(e.args[0])
                return st
        st["err"] = 11
        return st
    finally:
        V.vpu_exec = saved
        V.MOE_FSIG = saved_fsig


def topk_key(f):
    """rtl/vz_topk_radix.sv: fp32 bits -> order-preserving unsigned key (-0 == +0)"""
    f = np.asarray(f, np.uint32).copy()
    f[f == 0x80000000] = 0
    return np.where(f >> 31 == 1, ~f, f ^ np.uint32(0x80000000)).astype(np.uint32)


def topk_select(scores_u32, k):
    """the selection of rtl/vz_topk_radix.sv (and src/vz_ops2.c vz_dsa_select): k largest, ascending indices, lowest
    index first among equal k-th values. Returns (indices, passes, T) - T the k-th largest key (radix, MSB first)."""
    key = topk_key(scores_u32)
    n = len(key)
    if k >= n:
        return np.arange(n, dtype=np.uint32), 0, None
    T = 0
    for b in range(31, -1, -1):                       # T = max t with #{key >= t} >= k, built bit by bit
        c = T | (1 << b)
        if int(np.count_nonzero(key >= c)) >= k:
            T = c
    g = int(np.count_nonzero(key > T))
    eq = np.flatnonzero(key == T)[:k - g]
    sel = np.sort(np.concatenate([np.flatnonzero(key > T), eq])).astype(np.uint32)
    return sel, 34, T


def topk_exec(mem, a):
    """TOPKD descriptor at a: 0 scores 1 n 2 k 3 output 4 count. Returns the unit's error (0 ok, 1 n/k == 0 or NaN -> the
    engine reports 10, 2 range -> 15)."""
    N = len(mem)
    src, n, k, dst, cnt = (int(v) for v in mem[a:a + 5])
    if n == 0 or k == 0:
        return 1
    if src + n > N or dst + min(k, n) > N or cnt >= N:
        return 2
    sc = mem[src:src + n].copy()
    if k < n and np.any(((sc >> 23) & 0xFF == 0xFF) & (sc & 0x7FFFFF != 0)):
        return 3
    sel, _, _ = topk_select(sc, k)
    mem[dst:dst + len(sel)] = sel
    mem[cnt] = len(sel)
    return 0


SEQ2_SRCS = ["vz_vpu_simd.sv", "vz_fmul_pipe.sv", "vz_attn.sv", "vz_attn2.sv", "vz_moe.sv", "vz_tile.sv", "vz_epi_lane.sv", "vz_epi_pipe.sv",
             "vz_epi_prod.sv", "vz_fadd_pipe.sv", "vz_qmv_lane.sv", "vz_mx_lane.sv", "vz_qmv_unit.sv", "vz_dma_mo.sv", "vz_dma_w.sv", "vz_topk_radix.sv", "vz_engine2.sv",
             "tb/axi_mem_file.sv"]


def run_tb_engine2(mem, prog, ext_path, AW=18, L=16, DMAX=2048, gap=0, nload=None, ndump=None, hwe_at=-1, exe=None, maxcyc=200000000,
                   lat=0, dext_path=None, extra=()):
    """Returns (memory after (ndump words), status dict, DMA writes {byte address: word}, stdout).
    exe: a compiled simulator from compile_engine2 (re-used between runs)."""
    tmp = tempfile.mkdtemp(prefix="eng2_")
    nload = nload or len(mem)
    ndump = ndump or len(mem)
    V._wmem(os.path.join(tmp, "mem.hex"), mem[:nload])
    with open(os.path.join(tmp, "prog.hex"), "w") as f:
        f.write("\n".join(f"{w:032x}" for w in prog) + "\n")
    exe = exe or compile_engine2(AW, L, DMAX)
    cmd = ["vvp", "-n", exe] if exe.endswith(".vvp") else [exe]
    p = subprocess.run(cmd + [f"+MEM={tmp}/mem.hex", f"+PROG={tmp}/prog.hex", f"+NPROG={len(prog)}",
                        f"+OUT={tmp}/out.hex", f"+WOUT={tmp}/w.txt", f"+EXT={ext_path}", f"+GAP={gap}",
                        f"+NLOAD={nload}", f"+NDUMP={ndump}", f"+HWE_AT={hwe_at}", f"+MAXCYC={maxcyc}",
                        f"+LAT={lat}", f"+EXTSIZE={os.path.getsize(ext_path)}"] +
                       ([f"+DEXT={dext_path}", f"+DEXTSIZE={os.path.getsize(dext_path)}"] if dext_path else []) +
                       list(extra),
                       capture_output=True, text=True, timeout=6 * 3600)
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")), None)
    if line is None:
        raise RuntimeError("engine2 simulation failed:\n" + p.stdout[-3000:] + p.stderr[-3000:])
    st = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
    with open(os.path.join(tmp, "w.txt")) as f:
        wr = {int(a, 16): int(v, 16) for a, v in (ln.split() for ln in f if ln.strip())}
    out = V._rmem(os.path.join(tmp, "out.hex"))
    import shutil
    shutil.rmtree(tmp, True)                           # memory images (up to tens of MB each): do not accumulate
    return out, st, wr, p.stdout


def compile_engine2(AW=18, L=16, DMAX=2048, tool=None, IAW=9, QACT_AW=5, QMW=1, QWDW=256, MFS=0, QOUTS=4, VFP=0, DDW=32,
                    board=False, QMX=0, QLANES=16, QBANK_AW=12, QMEM=0, IMEM=0, XU=1):
    """board: build the FPGA board wrapper rtl/vz_engine2_axi.sv driven only through AXI-Lite (rtl/tb/tb_engine2_axi.sv,
    same plusargs / RESULT line) instead of the bare engine.
    IAW: program memory 2**IAW instructions; QACT_AW: QMV activation groups (K <= 64 * 2**QACT_AW). tool: "verilator" (default when installed; ~100x faster than Icarus on this design) or "icarus"."""
    import shutil
    tool = tool or ("verilator" if shutil.which("verilator") else "icarus")
    tbn = "tb_engine2_axi" if board else "tb_engine2"
    srcs = SEQ2_SRCS + (["vz_engine2_axi.sv"] if board else [])
    vzp = dict(QLANES=QLANES, QBANK_AW=QBANK_AW, QMEM=QMEM, IMEM=IMEM, XU=XU)      # VZP-1 parameters (defaults: unchanged)
    sram = os.path.join(os.path.dirname(RTL), "hardware", "void_zero_processor", "rtl", "sram")
    if QMEM or IMEM:                                   # SRAM-macro memories: wrapper + behavioural macro models
        srcs = srcs + [os.path.join(sram, "vz_sram_1p.sv"), os.path.join(sram, "ihp_sram_models.sv")]
    if tool == "verilator":
        tmp = tempfile.mkdtemp(prefix="eng2v_")
        atexit.register(shutil.rmtree, tmp, True)      # ~160 MB of objects per build; the binary lives per process
        subprocess.run(["verilator", "--binary", "--timing", "-j", "4", "-O3", "-Wno-fatal", "-Wno-lint", "-Wno-style",
                        "-Wno-TIMESCALEMOD", "-I" + RTL, "--top-module", tbn, f"-GAW={AW}", f"-GL={L}",
                        f"-GDMAX={DMAX}", f"-GIAW={IAW}", f"-GQACT_AW={QACT_AW}", f"-GQMW={QMW}", f"-GQWDW={QWDW}", f"-GMFS={MFS}", f"-GQOUTS={QOUTS}", f"-GVFP={VFP}", f"-GDDW={DDW}", f"-GQMX={QMX}"] + [f"-G{k}={v}" for k, v in vzp.items()] + ["-Mdir", tmp, "-o", "sim"] + [os.path.join(RTL, s) for s in srcs] +
                       [os.path.join(RTL, "tb", tbn + ".sv")], check=True, capture_output=True, text=True)
        return os.path.join(tmp, "sim")
    tmp = tempfile.mkdtemp(prefix="eng2c_")
    atexit.register(shutil.rmtree, tmp, True)
    exe = os.path.join(tmp, "sim.vvp")
    subprocess.run(["iverilog", "-g2012", "-I", RTL, "-o", exe, f"-P{tbn}.AW={AW}", f"-P{tbn}.L={L}",
                    f"-P{tbn}.DMAX={DMAX}", f"-P{tbn}.IAW={IAW}", f"-P{tbn}.QACT_AW={QACT_AW}", f"-P{tbn}.QMW={QMW}", f"-P{tbn}.QWDW={QWDW}", f"-P{tbn}.MFS={MFS}", f"-P{tbn}.QOUTS={QOUTS}", f"-P{tbn}.VFP={VFP}", f"-P{tbn}.DDW={DDW}", f"-P{tbn}.QMX={QMX}"] + [f"-P{tbn}.{k}={v}" for k, v in vzp.items()] + [os.path.join(RTL, s) for s in srcs] +
                   [os.path.join(RTL, "tb", tbn + ".sv")], check=True, capture_output=True, text=True)
    return exe


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()
