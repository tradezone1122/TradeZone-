#!/usr/bin/env python3
"""VOID ZERO A1 / A2: bit-exact model of the SIMD vector unit rtl/vz_vpu_simd.sv and of the descriptor attention engine
rtl/vz_attn2.sv (fused MAC attention, GQA, KV-cache strides).

The SIMD unit runs the SAME microprograms as the scalar VPU (tools/vz_vpu.py PROGS, rtl/vz_vpu_ucode.svh) on L lanes:
  * element-wise ops (ADD ... SUBS, not reductions): every element sees exactly the scalar micro-instructions, so
    results are bit-identical to the scalar VPU;
  * reductions (SUM, MAX, DOT, SUMSQ): lane l accumulates elements l, l + L, l + 2L, ... (from the op's init constant,
    in element order), then a pairwise tree combines lanes (2i, 2i + 1) -> i, log2(L) levels (FADD, or FMAX for MAX).
    The ORDER differs from the scalar VPU, so results differ in the last bits; accuracy is measured against float64;
  * 16 MV  (fused, attention scores):  d[j] = fp_mul(DOT(a[0:len], b + j*stride [0:len]), S)   for j < rows
            DOT as above (lane accumulators from +0, chunk order, then the tree);
  * 17 VM  (fused, attention output):  d[0:len] = sum_j a[j] * (b + j*stride)[0:len]           for j < rows
            per element: acc = +0; for j ascending: acc = fp_add(acc, fp_mul(a[j], V[j]))  (lane-local, no tree).
Cycle counts must equal the RTL counter (tests/test_rtl_simd.py checks every command).
Every number is an HDL-SIMULATION reference, nothing here is hardware.
"""
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vz_vpu as V  # noqa: E402
from vz_vpu import PROGS, CONSTS, VpuError, run_ucode, fmax_bits, _b2f, _f2b, _fadd, _fmul  # noqa: E402

OP_MV, OP_VM = 16, 17
ERR12 = "length > DMAX buffer"
_SCALAR_EXEC = V.vpu_exec_any          # captured: tools/vz_a5.py seq2_exec temporarily routes V.vpu_exec to the SIMD model


def _add(a, b):
    return _f2b(_fadd(_b2f(a), _b2f(b)))


def _mul(a, b):
    return _f2b(_fmul(_b2f(a), _b2f(b)))


def _tree(v, is_max):
    v = np.asarray(v, np.uint32).copy()
    while len(v) > 1:
        v = fmax_bits(v[0::2], v[1::2]) if is_max else _add(v[0::2], v[1::2])
    return v[0]


def lane_dot(x, y, L):
    """DOT on L lanes: lane accumulators from +0 in element order, then the pairwise tree (bit-exact with the RTL)"""
    n = len(x)
    rows = -(-n // L)
    acc = np.zeros(L, np.uint32)
    for r in range(rows):
        e = np.arange(r * L, min(n, r * L + L))
        l = e - r * L
        acc[l] = _add(acc[l], _mul(x[e], y[e]))
    return _tree(acc, False)


def simd_cycles(op, n, L, rows=1, DMAX=256, FP=0):
    """RTL cycle counter of one command (issue cycle .. done), see rtl/vz_vpu_simd.sv.
    FP = 1: microcode FMUL through the 3-stage pipelined multiplier (+3 cycles per FMUL per chunk)."""
    LW = L.bit_length() - 1
    C = -(-n // L)
    if op == OP_MV:
        return 1 + 2 + (C + 2) + rows * C + (3 + LW + 2) + 1
    if op == OP_VM:
        return 1 + rows * (C + 1) + 3 + C + 1
    name, prog, red, _, _, use_s = PROGS[op]
    np_ = len(prog) + (3 * sum(1 for w in prog if w >> 16 == 0) if FP else 0)
    if red:
        return 1 + (2 if use_s else 0) + C * (2 + np_ + 1) + LW + 1 + 1
    return 1 + (2 if use_s else 0) + C * (2 + np_ + 1 + 1) + 1


def simd_exec(mem, op, n, a, b, d, s, L, rows=0, stride=0, DMAX=256):
    """one command on the memory image (uint32 words); raises VpuError(code) exactly like the RTL"""
    N = len(mem)
    if op not in PROGS and op not in (OP_MV, OP_VM):        # 0..15, 16 MV, 17 VM, 20 CLIP; anything else: error 1
        raise VpuError(1)
    if n == 0 or (op in (OP_MV, OP_VM) and rows == 0):
        raise VpuError(2)
    if op == OP_MV:
        if n > DMAX:
            raise VpuError(12)
        if a + n > N:
            raise VpuError(3)
        if b + (rows - 1) * stride + n > N:
            raise VpuError(4)
        if d + rows > N:
            raise VpuError(5)
        if s >= N:
            raise VpuError(6)
        x = mem[a:a + n].copy()
        S = mem[s]
        out = np.zeros(rows, np.uint32)
        for j in range(rows):
            out[j] = _mul(lane_dot(x, mem[b + j * stride:b + j * stride + n], L), S)
        mem[d:d + rows] = out
        return
    if op == OP_VM:
        if n > DMAX:
            raise VpuError(12)
        if a + rows > N:
            raise VpuError(3)
        if b + (rows - 1) * stride + n > N:
            raise VpuError(4)
        if d + n > N:
            raise VpuError(5)
        p = mem[a:a + rows].copy()
        acc = np.zeros(n, np.uint32)
        for j in range(rows):
            acc = _add(acc, _mul(np.full(n, p[j], np.uint32), mem[b + j * stride:b + j * stride + n]))
        mem[d:d + n] = acc
        return
    name, prog, red, init, use_b, use_s = PROGS[op]
    if not red:
        _SCALAR_EXEC(mem, op, n, a, b, d, s)            # identical per element (same micro-instructions)
        return
    if a + n > N:
        raise VpuError(3)
    if use_b and b + n > N:
        raise VpuError(4)
    if d + 1 > N:
        raise VpuError(5)
    if use_s and s >= N:
        raise VpuError(6)
    regs = np.zeros((16, L), np.uint32)
    regs[4] = dict(CONSTS)[init]
    for r in range(-(-n // L)):
        e = np.arange(r * L, min(n, r * L + L))
        cnt = len(e)
        sub = regs[:, :cnt].copy()
        sub[0] = mem[a + e]
        sub[1] = mem[b + e] if use_b else 0
        run_ucode(prog, sub)
        regs[:, :cnt] = sub
    mem[d] = _tree(regs[4], name == "MAX")


# ------------------------------------------------------------------ attention by descriptor (rtl/vz_attn2.sv)
DESC = ["q", "k", "v", "n", "D", "out", "scale", "scr", "G", "kstride", "qstride", "ostride"]


def attn2_cmds(p):
    """SIMD command list for G query heads sharing one K / V (GQA). p: dict with DESC keys (G = 0 means 1).
    Per head: MV, MAX, SUBS, EXP, SUM, RECIP, SCALE, VM  (8 commands; scratch: n + 2 words at scr)."""
    G = max(1, p["G"])
    n, D, scr = p["n"], p["D"], p["scr"]
    VOP = V.VOP
    out = []
    for h in range(G):
        q, o = p["q"] + h * p["qstride"], p["out"] + h * p["ostride"]
        out += [(OP_MV, D, q, p["k"], scr, p["scale"], n, p["kstride"]),
                (VOP["MAX"], n, scr, 0, scr + n, 0, 0, 0),
                (VOP["SUBS"], n, scr, 0, scr, scr + n, 0, 0),
                (VOP["EXP"], n, scr, 0, scr, 0, 0, 0),
                (VOP["SUM"], n, scr, 0, scr + n, 0, 0, 0),
                (VOP["RECIP"], 1, scr + n, 0, scr + n + 1, 0, 0, 0),
                (VOP["SCALE"], n, scr, 0, scr, scr + n + 1, 0, 0),
                (OP_VM, D, scr, p["v"], o, 0, n, p["kstride"])]
    return out


def attn2_exec(mem, p, L, DMAX=256):
    if p["n"] == 0 or p["D"] == 0:
        raise VpuError(10)
    cyc = 0
    for op, ln, a, b, d, s, rows, stride in attn2_cmds(p):
        simd_exec(mem, op, ln, a, b, d, s, L, rows, stride, DMAX)
        cyc += simd_cycles(op, ln, L, rows, DMAX)
    return cyc


def attn_ref_f64(q, K, Vv, scale):
    """independent reference: float64 softmax attention of one query head"""
    s = (K.astype(np.float64) @ q.astype(np.float64)) * scale
    p = np.exp(s - s.max())
    p /= p.sum()
    return p @ Vv.astype(np.float64)


# ------------------------------------------------------------------ RTL harness
RTL = os.path.join(os.path.dirname(HERE), "rtl")


def _compile(srcs, tb, tmp, params):
    exe = os.path.join(tmp, "sim.vvp")
    P = [f"-P{tb[:-3]}.{k}={v}" for k, v in params.items()]
    subprocess.run(["iverilog", "-g2012", "-I", RTL, "-o", exe] + P + [os.path.join(RTL, s) for s in srcs] +
                   [os.path.join(RTL, "tb", tb)], check=True, capture_output=True, text=True)
    return exe


def run_tb_simd(mem, cmds, L=16, AW=12, DMAX=256, stall_pct=0, seed=1, FP=0):
    """cmds: (op, len, a, b, d, s, rows, stride). Returns (memory after, [(err, cycles)], stdout).
    stall_pct > 0 asserts the `stall` input on that % of cycles (pseudo-random): results must not change."""
    tmp = tempfile.mkdtemp(prefix="simd_")
    V._wmem(os.path.join(tmp, "mem.hex"), mem)
    with open(os.path.join(tmp, "cmds.hex"), "w") as f:
        for op, ln, a, b, d, s, rows, stride in cmds:
            f.write(f"{(op << 176) | (ln << 160) | (a << 128) | (b << 96) | (d << 64) | (s << 32) | (rows << 16) | stride:049x}\n")
    exe = _compile(["vz_vpu_simd.sv", "vz_fmul_pipe.sv"], "tb_vpu_simd.sv", tmp, dict(L=L, AW=AW, DMAX=DMAX, FP=FP))
    p = subprocess.run(["vvp", "-n", exe, f"+MEM={tmp}/mem.hex", f"+CMDS={tmp}/cmds.hex", f"+NCMD={len(cmds)}",
                        f"+OUT={tmp}/out.hex", f"+STALL={stall_pct}", f"+SEED={seed}"],
                       capture_output=True, text=True, timeout=7200)
    res = [(int(e), int(c)) for e, c in re.findall(r"CMD \d+ op=\d+ err=(\d+) cycles=(\d+)", p.stdout)]
    return V._rmem(os.path.join(tmp, "out.hex")), res, p.stdout


def run_tb_attn2(mem, desc_addr, L=16, AW=12, DMAX=256, stall_pct=0, seed=1):
    """runs rtl/vz_attn2.sv + rtl/vz_vpu_simd.sv; the descriptor must already be in `mem` at desc_addr.
    Returns (memory after, status dict: err, cycles (engine busy cycles incl. stalls), vpu_cycles (un-stalled))"""
    tmp = tempfile.mkdtemp(prefix="attn2_")
    V._wmem(os.path.join(tmp, "mem.hex"), mem)
    exe = _compile(["vz_vpu_simd.sv", "vz_attn2.sv"], "tb_attn2.sv", tmp, dict(L=L, AW=AW, DMAX=DMAX))
    p = subprocess.run(["vvp", "-n", exe, f"+MEM={tmp}/mem.hex", f"+OUT={tmp}/out.hex", f"+DESC={desc_addr}",
                        f"+STALL={stall_pct}", f"+SEED={seed}"], capture_output=True, text=True, timeout=7200)
    line = next(ln for ln in p.stdout.splitlines() if ln.startswith("RESULT"))
    st = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
    return V._rmem(os.path.join(tmp, "out.hex")), st, p.stdout


def attn2_layout(n, D, G, N, kv_heads=1, kvh=0, rng=None, scale=None):
    """memory image for G query heads over an interleaved KV cache [pos][kv_heads][D] (kv head kvh used).
    Returns (mem, desc_addr, params, (q (G, D), K (n, D), V (n, D), scale))."""
    rng = rng or np.random.default_rng(0)
    mem = np.zeros(N, np.uint32)
    stride = kv_heads * D
    Kc = rng.standard_normal((n, kv_heads, D)).astype(np.float32)
    Vc = rng.standard_normal((n, kv_heads, D)).astype(np.float32)
    q = (rng.standard_normal((G, D)) * 0.6).astype(np.float32)
    scale = np.float32(scale if scale is not None else 1.0 / np.sqrt(D))
    base_k = 64
    base_v = base_k + n * stride
    qa = base_v + n * stride
    out = qa + G * D
    scr = -(-(out + G * D) // 16) * 16 + 3                 # deliberately not lane-aligned
    sca = scr + n + 8
    desc = sca + 1
    assert desc + 12 <= N, "memory too small"
    mem[base_k:base_k + n * stride] = Kc.reshape(-1).view(np.uint32)
    mem[base_v:base_v + n * stride] = Vc.reshape(-1).view(np.uint32)
    mem[qa:qa + G * D] = q.reshape(-1).view(np.uint32)
    mem[sca] = np.float32(scale).view(np.uint32)
    p = dict(q=qa, k=base_k + kvh * D, v=base_v + kvh * D, n=n, D=D, out=out, scale=sca, scr=scr, G=G,
             kstride=stride, qstride=D, ostride=D)
    mem[desc:desc + 12] = [p[k] for k in DESC]
    return mem, desc, p, (q, Kc[:, kvh], Vc[:, kvh], float(scale))
