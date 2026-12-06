#!/usr/bin/env python3
"""VOID ZERO H3-H6: microcode, bit-exact reference models and the VZX-H assembler for the RTL vector unit (VPU),
attention engine, MoE engine and hardware sequencer (rtl/vz_vpu.sv, vz_attn.sv, vz_moe.sv, vz_seq.sv).

Single source of truth: the VPU microprograms are defined HERE and emitted to rtl/vz_vpu_ucode.svh
(`python3 tools/vz_vpu.py gen`), and the numpy models below interpret the SAME micro-instructions with the same
fp32 semantics as rtl/vz_fp32.svh (round to nearest even, flush-to-zero; tools/vz_hdl.py fp_mul / fp_add), so RTL
results must be BIT-IDENTICAL to these models. Accuracy against true math (np.exp, 1/sqrt, ...) is measured separately.

Micro-instruction (20 bits): op[19:16] d[15:12] a[11:6] b[5:0]; operand < 16 = register, 32..63 = constant ROM.
Element convention: r0 = A[i], r1 = B[i], r2 = scalar S, r3 = element result, r4 = reduction accumulator.
Every value is an HDL-SIMULATION reference; nothing here is hardware.
"""
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from vz_hdl import fp_add as _fadd, fp_mul as _fmul  # noqa: E402

# ------------------------------------------------------------------ micro-op set
UOPS = ["FMUL", "FADD", "FSUB", "FMAX", "FMIN", "ISUB", "ISHR1", "AND", "XOR", "LDEX", "MOV"] + [None] * 4 + ["END"]
U = {n: i for i, n in enumerate(UOPS) if n}


def f2b(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


CONSTS = [  # (name, uint32 bits)
    ("SIGN", 0x80000000), ("ABSM", 0x7FFFFFFF), ("ZERO", 0), ("ONE", f2b(1.0)), ("TWO", f2b(2.0)),
    ("HALF", f2b(0.5)), ("THREEHALF", f2b(1.5)), ("NEG_INF_ISH", f2b(-3.0e38)),
    ("EXP_LO", f2b(-87.0)), ("EXP_HI", f2b(88.0)), ("LOG2E", f2b(1.4426950408889634)), ("RNDM", 0x4B400000),
    ("LN2HI", f2b(0.693145751953125)), ("LN2LO", f2b(1.428606820309417e-06)),
    ("C7", f2b(1 / 5040)), ("C6", f2b(1 / 720)), ("C5", f2b(1 / 120)), ("C4", f2b(1 / 24)), ("C3", f2b(1 / 6)),
    ("RCP_MAGIC", 0x7EF311C7), ("RSQ_MAGIC", 0x5F375A86), ("SIG_LO", f2b(-80.0)), ("SIG_HI", f2b(80.0)),
]
C = {n: 32 + i for i, (n, _) in enumerate(CONSTS)}
assert len(CONSTS) <= 32


def ui(op, d=0, a=0, b=0):
    return (U[op] << 16) | (d << 12) | (a << 6) | b


# ------------------------------------------------------------------ microprogram building blocks
def m_exp(x, out):
    """e^x: clamp to [-87, 88], n = rne(x log2e) (magic-number rounding), Cody-Waite r = x - n ln2_hi - n ln2_lo,
    degree-7 Taylor polynomial (Horner), scale by 2^n with an exponent add. Uses r5..r12."""
    return [ui("FMAX", 5, x, C["EXP_LO"]), ui("FMIN", 5, 5, C["EXP_HI"]),
            ui("FMUL", 6, 5, C["LOG2E"]), ui("FADD", 7, 6, C["RNDM"]), ui("FSUB", 8, 7, C["RNDM"]),
            ui("ISUB", 9, 7, C["RNDM"]),
            ui("FMUL", 10, 8, C["LN2HI"]), ui("FSUB", 11, 5, 10), ui("FMUL", 10, 8, C["LN2LO"]), ui("FSUB", 11, 11, 10),
            ui("FMUL", 12, 11, C["C7"]), ui("FADD", 12, 12, C["C6"]),
            ui("FMUL", 12, 12, 11), ui("FADD", 12, 12, C["C5"]),
            ui("FMUL", 12, 12, 11), ui("FADD", 12, 12, C["C4"]),
            ui("FMUL", 12, 12, 11), ui("FADD", 12, 12, C["C3"]),
            ui("FMUL", 12, 12, 11), ui("FADD", 12, 12, C["HALF"]),
            ui("FMUL", 12, 12, 11), ui("FADD", 12, 12, C["ONE"]),
            ui("FMUL", 12, 12, 11), ui("FADD", 12, 12, C["ONE"]),
            ui("LDEX", out, 12, 9)]


def m_recip(x, out):
    """1/x: magic-constant seed on |x|, 3 Newton steps y <- y (2 - |x| y), sign restored. Valid for normal |x| in
    [2^-125, 2^125]. Uses r13..r15, r5."""
    return [ui("AND", 13, x, C["ABSM"]), ui("ISUB", 14, C["RCP_MAGIC"], 13)] + \
        [u for _ in range(3) for u in (ui("FMUL", 15, 13, 14), ui("FSUB", 15, C["TWO"], 15), ui("FMUL", 14, 14, 15))] + \
        [ui("AND", 5, x, C["SIGN"]), ui("XOR", out, 14, 5)]


def m_rsqrt(x, out):
    """1/sqrt(x), x > 0 normal: magic seed (<= 3.4 % error), 3 Newton steps y <- y (1.5 - 0.5 x y^2). Uses r13..r15."""
    return [ui("ISHR1", 14, x), ui("ISUB", 14, C["RSQ_MAGIC"], 14), ui("FMUL", 13, x, C["HALF"])] + \
        [u for _ in range(3) for u in (ui("FMUL", 15, 14, 14), ui("FMUL", 15, 15, 13), ui("FSUB", 15, C["THREEHALF"], 15),
                                       ui("FMUL", 14, 14, 15))] + [ui("MOV", out, 14)]


def m_sigmoid(x, out):
    """1 / (1 + e^-x), x clamped to [-80, 80] (keeps 1 + e^-x inside the reciprocal's range). Result in `out`;
    the clamped x is left in r3 is NOT guaranteed — callers that need x keep it elsewhere."""
    return [ui("FMAX", 6, x, C["SIG_LO"]), ui("FMIN", 6, 6, C["SIG_HI"]), ui("XOR", 6, 6, C["SIGN"])] + \
        m_exp(6, 12) + [ui("FADD", 12, 12, C["ONE"])] + m_recip(12, out)


def m_expm1_q(y, out):
    """e^y - 1 WITHOUT cancellation (A10): same range reduction as m_exp (y = n ln2 + r), but the Horner chain stops
    before its final "+1", so q = e^r - 1 = r (1 + r (1/2 + ...)) keeps full relative precision for small r; then
    e^y - 1 = 2^n q + (2^n - 1) (for n = 0 the second term is exactly 0). Uses r5..r13."""
    return [ui("FMAX", 5, y, C["EXP_LO"]), ui("FMIN", 5, 5, C["EXP_HI"]),
            ui("FMUL", 6, 5, C["LOG2E"]), ui("FADD", 7, 6, C["RNDM"]), ui("FSUB", 8, 7, C["RNDM"]),
            ui("ISUB", 9, 7, C["RNDM"]),
            ui("FMUL", 10, 8, C["LN2HI"]), ui("FSUB", 11, 5, 10), ui("FMUL", 10, 8, C["LN2LO"]), ui("FSUB", 11, 11, 10),
            ui("FMUL", 12, 11, C["C7"]), ui("FADD", 12, 12, C["C6"]),
            ui("FMUL", 12, 12, 11), ui("FADD", 12, 12, C["C5"]),
            ui("FMUL", 12, 12, 11), ui("FADD", 12, 12, C["C4"]),
            ui("FMUL", 12, 12, 11), ui("FADD", 12, 12, C["C3"]),
            ui("FMUL", 12, 12, 11), ui("FADD", 12, 12, C["HALF"]),
            ui("FMUL", 12, 12, 11), ui("FADD", 12, 12, C["ONE"]),
            ui("FMUL", 12, 12, 11),                                   # q = e^r - 1
            ui("LDEX", 10, 12, 9), ui("LDEX", 13, C["ONE"], 9), ui("FSUB", 13, 13, C["ONE"]),
            ui("FADD", out, 10, 13)]


def m_tanh(x, out):
    """tanh(x) = sign(x) * (-E / (2 + E)), E = e^{-2|x|} - 1 in (-1, 0] from m_expm1_q (no 2 sigma(2x) - 1
    cancellation near 0). Uses r1, r2, r4 as scratch (TANH is element-wise without B / S), r5..r15."""
    return [ui("AND", 1, x, C["ABSM"]), ui("AND", 2, x, C["SIGN"]), ui("FMUL", 4, 1, C["TWO"]),
            ui("XOR", 4, 4, C["SIGN"])] + m_expm1_q(4, 4) + \
        [ui("FADD", 6, 4, C["TWO"])] + m_recip(6, 7) + \
        [ui("FSUB", 4, C["ZERO"], 4), ui("FMUL", out, 4, 7), ui("XOR", out, out, 2)]   # 0 - E: +0 stays +0


PROGS = {  # VPU command op -> (microprogram, reduce?, accumulator init constant, uses B, uses S)
    0: ("ADD", [ui("FADD", 3, 0, 1)], False, None, True, False),
    1: ("MUL", [ui("FMUL", 3, 0, 1)], False, None, True, False),
    2: ("SCALE", [ui("FMUL", 3, 0, 2)], False, None, False, True),
    3: ("ADDS", [ui("FADD", 3, 0, 2)], False, None, False, True),
    4: ("EXP", m_exp(0, 3), False, None, False, False),
    5: ("SIGMOID", m_sigmoid(0, 3), False, None, False, False),
    6: ("SILU", m_sigmoid(0, 3) + [ui("FMUL", 3, 3, 0)], False, None, False, False),
    7: ("SILU_MUL", m_sigmoid(0, 3) + [ui("FMUL", 3, 3, 0), ui("FMUL", 3, 3, 1)], False, None, True, False),
    8: ("RSQRT", m_rsqrt(0, 3), False, None, False, False),
    9: ("RECIP", m_recip(0, 3), False, None, False, False),
    10: ("AXPY", [ui("FMUL", 3, 0, 2), ui("FADD", 3, 3, 1)], False, None, True, True),
    11: ("SUM", [ui("FADD", 4, 4, 0)], True, "ZERO", False, False),
    12: ("MAX", [ui("FMAX", 4, 4, 0)], True, "NEG_INF_ISH", False, False),
    13: ("DOT", [ui("FMUL", 5, 0, 1), ui("FADD", 4, 4, 5)], True, "ZERO", True, False),
    14: ("SUMSQ", [ui("FMUL", 5, 0, 0), ui("FADD", 4, 4, 5)], True, "ZERO", False, False),
    15: ("SUBS", [ui("FSUB", 3, 0, 2)], False, None, False, True),
    # VZX-H v2 extension (SIMD VPU only; the v1 scalar VPU keeps rejecting every op >= 16 with error 1).
    # Appended after op 15, so the ROM addresses of ops 0..15 do not move. Ops 18, 19 stay undefined (error 1).
    # CLIP: d = clamp(a, -s, s) (OLMo clip_qkv; the C runtime's VOP_CLIP for every non-NaN input; a NaN input gives
    # +s / -s by the total order of FMAX / FMIN instead of NaN - see docs/VZXH_COMPAT_CLIP.md).
    20: ("CLIP", [ui("XOR", 5, 2, C["SIGN"]), ui("FMAX", 3, 0, 5), ui("FMIN", 3, 3, 2)], False, None, False, True),
    # A10: TANH as ONE microprogram (Kimi SiTU: b tanh(g / b), lb tanh(u / lb)); replaces 2 sigma(2y) - 1 (cancellation)
    21: ("TANH", m_tanh(0, 3), False, None, False, False),
    # A6: RELU d = max(a, +0) (Kimi DSA indexer: sum_h w_h relu(q_h . k_j)); FMAX total order: relu(-0) = +0, as the
    # C runtime's (d > 0 ? d : 0); a NaN input is not defined here (the indexer scores are finite by construction)
    22: ("RELU", [ui("FMAX", 3, 0, C["ZERO"])], False, None, False, False),
}
V1_MAX_OP = 15          # rtl/vz_vpu.sv (scalar VPU) decodes 4-bit ops only
VOP = {v[0]: k for k, v in PROGS.items()}


def layout():
    """ROM image: every program followed by END; entry addresses"""
    rom, entry = [], {}
    for op in sorted(PROGS):
        entry[op] = len(rom)
        rom += PROGS[op][1] + [ui("END")]
    return rom, entry


# ------------------------------------------------------------------ bit-exact micro-op interpreter (vectorised)
def _b2f(u):
    return np.asarray(u, np.uint32).view(np.float32)


def _f2b(f):
    return np.asarray(f, np.float32).view(np.uint32)


def _key(u):
    u = np.asarray(u, np.uint32)
    return np.where(u >> 31, ~u, u | np.uint32(0x80000000)).astype(np.uint32)


def fmax_bits(a, b):
    """RTL FMAX: a if key(a) > key(b) else b (total order on the bit patterns; -0 < +0)"""
    return np.where(_key(a) > _key(b), a, b).astype(np.uint32)


def fmin_bits(a, b):
    return np.where(_key(a) < _key(b), a, b).astype(np.uint32)


def ldex_bits(a, n):
    """a * 2^n by exponent addition: zero stays zero, result exponent <= 0 -> signed zero, >= 255 -> signed inf"""
    a = np.asarray(a, np.uint32)
    n = np.asarray(n, np.uint32).view(np.int32).astype(np.int64)
    e = ((a >> 23) & 0xFF).astype(np.int64)
    ne = e + n
    s = a & np.uint32(0x80000000)
    r = (s | (np.clip(ne, 0, 255).astype(np.uint32) << 23) | (a & np.uint32(0x7FFFFF))).astype(np.uint32)
    r = np.where(ne <= 0, s, r)
    r = np.where(ne >= 255, s | np.uint32(0x7F800000), r)
    return np.where(e == 0, a, r).astype(np.uint32)


def run_ucode(prog, regs):
    """regs: (16, n) uint32 array, modified in place"""
    cval = np.array([v for _, v in CONSTS], np.uint32)

    def rd(i):
        return regs[i] if i < 16 else np.full(regs.shape[1], cval[i - 32], np.uint32)

    for w in prog:
        op, d, a, b = w >> 16, (w >> 12) & 15, (w >> 6) & 63, w & 63
        A, B = rd(a), rd(b)
        n = UOPS[op]
        if n == "FMUL":
            r = _f2b(_fmul(_b2f(A), _b2f(B)))
        elif n == "FADD":
            r = _f2b(_fadd(_b2f(A), _b2f(B)))
        elif n == "FSUB":
            r = _f2b(_fadd(_b2f(A), _b2f(B ^ np.uint32(0x80000000))))
        elif n == "FMAX":
            r = fmax_bits(A, B)
        elif n == "FMIN":
            r = fmin_bits(A, B)
        elif n == "ISUB":
            r = A - B                          # uint32 wrap-around, as in the RTL
        elif n == "ISHR1":
            r = A >> np.uint32(1)
        elif n == "AND":
            r = A & B
        elif n == "XOR":
            r = A ^ B
        elif n == "LDEX":
            r = ldex_bits(A, B)
        elif n == "MOV":
            r = A
        else:
            raise ValueError(n)
        regs[d] = np.asarray(r, np.uint32)
    return regs


# ------------------------------------------------------------------ VPU command model (memory of uint32 words)
class VpuError(Exception):
    pass


ERR = {1: "illegal op", 2: "len zero", 3: "A range", 4: "B range", 5: "D range", 6: "S range", 7: "write while busy",
       8: "write address", 9: "illegal instruction", 10: "attn/moe parameter", 11: "instruction memory range"}


def vpu_cycles(op, n):
    """RTL timing model of one VPU command (must match the RTL perf counter): 1 issue + (S read 2) +
    per element (2 read + len(ucode) + 1 END + 1 store) + reduce store 1 + done 1"""
    name, prog, red, _, _, use_s = PROGS[op]
    return 1 + (2 if use_s else 0) + n * (2 + len(prog) + 1 + (0 if red else 1)) + (1 if red else 0) + 1


def vpu_exec(mem, op, n, a, b, d, s):
    """the v1 scalar VPU (rtl/vz_vpu.sv): ops 0..15"""
    if op not in PROGS or op > V1_MAX_OP:
        raise VpuError(1)
    return vpu_exec_any(mem, op, n, a, b, d, s)


def vpu_exec_any(mem, op, n, a, b, d, s):
    """one element-wise / reduction microprogram, any op of PROGS (used by the SIMD model as well)"""
    if op not in PROGS:
        raise VpuError(1)
    name, prog, red, init, use_b, use_s = PROGS[op]
    N = len(mem)
    if n == 0:
        raise VpuError(2)
    if a + n > N:
        raise VpuError(3)
    if use_b and b + n > N:
        raise VpuError(4)
    if d + (1 if red else n) > N:
        raise VpuError(5)
    if use_s and s >= N:
        raise VpuError(6)
    if not red:
        regs = np.zeros((16, n), np.uint32)
        regs[0] = mem[a:a + n]
        if use_b:
            regs[1] = mem[b:b + n]
        if use_s:
            regs[2] = mem[s]
        run_ucode(prog, regs)
        mem[d:d + n] = regs[3]
        return
    regs = np.zeros((16, 1), np.uint32)       # sequential accumulation, element 0 first
    regs[4] = dict(CONSTS)[init]
    for i in range(n):
        regs[0, 0] = mem[a + i]
        if use_b:
            regs[1, 0] = mem[b + i]
        run_ucode(prog, regs)
    mem[d] = regs[4, 0]


# ------------------------------------------------------------------ attention engine model (rtl/vz_attn.sv)
def attn_cmds(q, k, v, n, D, out, scr, scale):
    """VPU command sequence of one attention head (q: D words, k / v: n rows of D words, out: D words,
    scr: n + 2 words of scratch, scale: address of the fp32 softmax scale)"""
    c = [(VOP["DOT"], D, q, k + j * D, scr + j, 0) for j in range(n)]
    c += [(VOP["SCALE"], n, scr, 0, scr, scale), (VOP["MAX"], n, scr, 0, scr + n, 0),
          (VOP["SUBS"], n, scr, 0, scr, scr + n), (VOP["EXP"], n, scr, 0, scr, 0), (VOP["SUM"], n, scr, 0, scr + n, 0),
          (VOP["RECIP"], 1, scr + n, 0, scr + n + 1, 0), (VOP["SCALE"], n, scr, 0, scr, scr + n + 1),
          (VOP["SCALE"], D, v, 0, out, scr)]
    c += [(VOP["AXPY"], D, v + j * D, out, out, scr + j) for j in range(1, n)]
    return c


def attn_exec(mem, q, k, v, n, D, out, scr, scale):
    cyc = 0
    for cmd in attn_cmds(q, k, v, n, D, out, scr, scale):
        vpu_exec(mem, *cmd)
        cyc += vpu_cycles(cmd[0], cmd[1])
    return cyc


# ------------------------------------------------------------------ MoE engine model (rtl/vz_moe.sv)
MOE_FSIG = False      # A3: model of vz_moe FSIG = 1 (rtl/vz_engine2.sv MFS = 1); set by vz_a5.seq2_exec(MFS=1)


def moe_route(mem, logits, E, k, mode, bias, wout, idout, scr, scale, renorm=True):
    """mode 0: softmax over E, top-k on the probabilities (OLMoE / Qwen-MoE);
       mode 1: sigmoid, top-k on sigmoid + bias, weights from the un-biased sigmoid (DeepSeek-V3 / Kimi).
       renorm: weights / sum(weights). Then weights *= mem[scale]. Ties: lowest expert index.
       Output: k weights at wout, k expert ids (uint32) at idout. scr: 2E + 2 words."""
    if mode == 0:
        for c in [(VOP["MAX"], E, logits, 0, scr + E, 0), (VOP["SUBS"], E, logits, 0, scr, scr + E), (VOP["EXP"], E, scr, 0, scr, 0),
                  (VOP["SUM"], E, scr, 0, scr + E, 0), (VOP["RECIP"], 1, scr + E, 0, scr + E + 1, 0),
                  (VOP["SCALE"], E, scr, 0, scr, scr + E + 1)]:
            vpu_exec(mem, *c)
        key = mem[scr:scr + E].copy()
        val = key
    elif MOE_FSIG:
        # fused sigmoid pipeline: the same SIGMOID microprogram and key add per element, no scratch writes
        regs = np.zeros((16, E), np.uint32)
        regs[0] = mem[logits:logits + E]
        run_ucode(PROGS[VOP["SIGMOID"]][1], regs)
        val = regs[3].copy()
        key = _f2b(_fadd(_b2f(val), _b2f(mem[bias:bias + E].copy()))).astype(np.uint32)
    else:
        vpu_exec(mem, VOP["SIGMOID"], E, logits, 0, scr, 0)
        vpu_exec(mem, VOP["ADD"], E, scr, bias, scr + E + 2, 0)      # selection key, kept in scratch
        val = mem[scr:scr + E].copy()
        key = mem[scr + E + 2:scr + 2 * E + 2].copy()
    sel, used = [], np.zeros(E, bool)
    kk = _key(key)
    for _ in range(k):
        best = -1
        for e in range(E):                       # strict '>' scan in ascending order: lowest index wins ties
            if not used[e] and (best < 0 or kk[e] > kk[best]):
                best = e
        used[best] = True
        sel.append(best)
    mem[wout:wout + k] = val[sel]
    mem[idout:idout + k] = np.array(sel, np.uint32)
    if renorm:
        vpu_exec(mem, VOP["SUM"], k, wout, 0, scr + E, 0)
        vpu_exec(mem, VOP["RECIP"], 1, scr + E, 0, scr + E + 1, 0)
        vpu_exec(mem, VOP["SCALE"], k, wout, 0, wout, scr + E + 1)
    vpu_exec(mem, VOP["SCALE"], k, wout, 0, wout, scale)
    return sel


def moe_combine(mem, y, w, k, D, out):
    """out = sum_j w[j] * Y_j, Y_j at y + j*D (expert outputs, produced by QMV tiles)"""
    vpu_exec(mem, VOP["SCALE"], D, y, 0, out, w)
    for j in range(1, k):
        vpu_exec(mem, VOP["AXPY"], D, y + j * D, out, out, w + j)


def rmsnorm_cmds(x, wt, out, D, eps, invd, scr):
    return [(VOP["SUMSQ"], D, x, 0, scr, 0), (VOP["SCALE"], 1, scr, 0, scr, invd), (VOP["ADDS"], 1, scr, 0, scr, eps),
            (VOP["RSQRT"], 1, scr, 0, scr, 0), (VOP["SCALE"], D, x, 0, out, scr), (VOP["MUL"], D, out, wt, out, 0)]


# ------------------------------------------------------------------ VZX-H instructions (128 bit) and sequencer model
# [127:120] op  [119:112] sub  [111:96] len  [95:80] a  [79:64] b  [63:48] d  [47:32] s  [31:16] x0  [15:0] x1
H_OPS = {"END": 0, "VPU": 1, "ATT": 2, "ROUTE": 3, "COMB": 4, "NORM": 5}


def h_ins(op, sub=0, ln=0, a=0, b=0, d=0, s=0, x0=0, x1=0):
    return (H_OPS[op] << 120) | (sub << 112) | (ln << 96) | (a << 80) | (b << 64) | (d << 48) | (s << 32) | (x0 << 16) | x1


def h_fields(w):
    return dict(op=w >> 120, sub=(w >> 112) & 255, ln=(w >> 96) & 0xFFFF, a=(w >> 80) & 0xFFFF, b=(w >> 64) & 0xFFFF,
                d=(w >> 48) & 0xFFFF, s=(w >> 32) & 0xFFFF, x0=(w >> 16) & 0xFFFF, x1=w & 0xFFFF)


def seq_exec(mem, prog):
    """Sequencer model. ATT: a=q b=k x0=v d=out ln=n x1=D s=scale sub=scratch base / 0 -> d + D.
    ROUTE: a=logits b=bias ln=E (<= 1024) sub=k (1..31) | mode<<6 | no_renorm<<7 d=weights x0=ids x1=scratch s=scale.
    COMB: a=Y b=w ln=D sub=k d=out.  NORM: a=x b=weight d=out ln=D s=eps x0=1/D x1=scratch.
    Returns ('done' | error code, executed instructions)."""
    for pc, w in enumerate(prog):
        f = h_fields(w)
        op = f["op"]
        try:
            if op == 0:
                return "done", pc + 1
            if op == 1:
                vpu_exec(mem, f["sub"], f["ln"], f["a"], f["b"], f["d"], f["s"])
            elif op == 2:
                if f["ln"] == 0 or f["x1"] == 0:
                    raise VpuError(10)
                attn_exec(mem, f["a"], f["b"], f["x0"], f["ln"], f["x1"], f["d"], f["d"] + f["x1"], f["s"])
            elif op == 3:
                k, mode, norm_off = f["sub"] & 31, (f["sub"] >> 6) & 1, (f["sub"] >> 7) & 1
                if k == 0 or k > f["ln"] or f["ln"] > 1024 or f["ln"] == 0 or (f["sub"] >> 5) & 1:
                    raise VpuError(10)
                moe_route(mem, f["a"], f["ln"], k, mode, f["b"], f["d"], f["x0"], f["x1"], f["s"], not norm_off)
            elif op == 4:
                if f["sub"] == 0 or f["sub"] > 31 or f["ln"] == 0:
                    raise VpuError(10)
                moe_combine(mem, f["a"], f["b"], f["sub"], f["ln"], f["d"])
            elif op == 5:
                for c in rmsnorm_cmds(f["a"], f["b"], f["d"], f["ln"], f["s"], f["x0"], f["x1"]):
                    vpu_exec(mem, *c)
            else:
                raise VpuError(9)
        except VpuError as e:
            return int(str(e.args[0])), pc + 1
    return 11, len(prog)


# ------------------------------------------------------------------ RTL include generation
def gen_svh(path=os.path.join(ROOT, "rtl", "vz_vpu_ucode.svh")):
    rom, entry = layout()
    L = ["// GENERATED by tools/vz_vpu.py gen — do not edit. VPU microcode ROM, entry table and constant ROM.",
         f"// {len(rom)} micro-instructions",
         "function automatic logic [19:0] urom(input logic [8:0] a);", "    case (a)"]
    L += [f"        9'd{i}: urom = 20'h{w:05X};" for i, w in enumerate(rom)]
    L += ["        default: urom = 20'hF0000;", "    endcase", "endfunction", "",
          "function automatic logic [8:0] uentry(input logic [4:0] op);", "    case (op)"]
    L += [f"        5'd{op}: uentry = 9'd{e};   // {PROGS[op][0]}" for op, e in sorted(entry.items())]
    L += ["        default: uentry = 9'd0;", "    endcase", "endfunction", "",
          "function automatic logic [31:0] ucon(input logic [4:0] i);", "    case (i)"]
    L += [f"        5'd{i}: ucon = 32'h{v:08X};   // {n}" for i, (n, v) in enumerate(CONSTS)]
    L += ["        default: ucon = 32'h0;", "    endcase", "endfunction", "",
          "// op properties: {reduce, uses_b, uses_s}, reduction init constant index",
          "function automatic logic [2:0] uprop(input logic [4:0] op);", "    case (op)"]
    for op in sorted(PROGS):
        _, _, red, init, ub, us = PROGS[op]
        L.append(f"        5'd{op}: uprop = 3'b{int(red)}{int(ub)}{int(us)};")
    L += ["        default: uprop = 3'b000;", "    endcase", "endfunction",
          "function automatic logic [4:0] uinit(input logic [4:0] op);", "    case (op)"]
    for op in sorted(PROGS):
        init = PROGS[op][3]
        if init:
            L.append(f"        5'd{op}: uinit = 5'd{C[init] - 32};")
    L += ["        default: uinit = 5'd2;", "    endcase", "endfunction", ""]
    with open(path, "w") as f:
        f.write("\n".join(L))
    return path


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "gen":
        p = gen_svh()
        rom, entry = layout()
        print(f"{p}: {len(rom)} micro-instructions, {len(entry)} programs")
        for op in sorted(PROGS):
            print(f"  {op:2d} {PROGS[op][0]:9s} {len(PROGS[op][1]):3d} uops, {vpu_cycles(op, 1)} cycles/elem-cmd(n=1)")


# ------------------------------------------------------------------ RTL simulation harness (Icarus Verilog)
import re  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402

RTL = os.path.join(ROOT, "rtl")


def _compile(srcs, tb, tmp, params=None, defines=()):
    exe = os.path.join(tmp, "sim.vvp")
    P = [f"-P{tb[:-3]}.{k}={v}" for k, v in (params or {}).items()] + [f"-D{d}" for d in defines]
    subprocess.run(["iverilog", "-g2012", "-I", RTL, "-o", exe] + P + [os.path.join(RTL, s) for s in srcs] +
                   [os.path.join(RTL, "tb", tb)], check=True, capture_output=True, text=True)
    return exe


def _wmem(path, mem):
    with open(path, "w") as f:
        f.write("\n".join(f"{int(v):08x}" for v in mem) + "\n")


def _rmem(path):
    with open(path) as f:
        return np.array([int(x, 16) for x in f.read().split()], np.uint32)


def run_tb_vpu(mem, cmds, AW=12):
    """cmds: (op, len, a, b, d, s). Returns (memory after, per-command (err, cycles), stdout)"""
    tmp = tempfile.mkdtemp(prefix="vpu_")
    _wmem(os.path.join(tmp, "mem.hex"), mem)
    with open(os.path.join(tmp, "cmds.hex"), "w") as f:
        for op, ln, a, b, d, s in cmds:
            f.write(f"{(op << 80) | (ln << 64) | (a << 48) | (b << 32) | (d << 16) | s:028x}\n")
    exe = _compile(["vz_vpu.sv"], "tb_vpu.sv", tmp)
    p = subprocess.run(["vvp", "-n", exe, f"+MEM={tmp}/mem.hex", f"+CMDS={tmp}/cmds.hex", f"+NCMD={len(cmds)}",
                        f"+OUT={tmp}/out.hex"], capture_output=True, text=True, timeout=3600)
    res = [(int(e), int(c)) for e, c in re.findall(r"CMD \d+ op=\d+ err=(\d+) cycles=(\d+)", p.stdout)]
    return _rmem(os.path.join(tmp, "out.hex")), res, p.stdout


# ------------------------------------------------------------------ H2 lanes
def fp32_lane_ref(w, x, NE=4):
    """bit-exact model of rtl/vz_fp32_lane.sv: rows of w (M, K) . x (K), K multiple of NE"""
    M, K = w.shape
    p = _fmul(w.astype(np.float32), x.astype(np.float32)[None, :]).reshape(M, K // NE, NE)
    lv = [p[:, :, e] for e in range(NE)]
    while len(lv) > 1:
        lv = [_fadd(lv[2 * e], lv[2 * e + 1]) for e in range(len(lv) // 2)]
    t = lv[0]
    acc = t[:, 0].copy()
    for j in range(1, K // NE):
        acc = _fadd(acc, t[:, j])
    return acc.astype(np.float32)


def load_raw(vzm, name):
    import vz_import as I
    _, ents = I.read_vzm(vzm)
    e = next(e for e in ents if e["name"] == name)
    with open(vzm, "rb") as f:
        f.seek(e["offset"])
        return e["dtype"], f.read(e["nbytes"]), e["shape"]


def run_tb_lanes(q8_codes, q8_act, f32_w, f32_x, NE=4):
    """q8_codes (n, 64) uint8, q8_act (n, 64) int8 -> RTL dots; f32_w (M, K), f32_x (K) -> RTL row results (bits)"""
    tmp = tempfile.mkdtemp(prefix="lanes_")
    with open(os.path.join(tmp, "q8.hex"), "w") as f:
        for c, a in zip(q8_codes, q8_act):
            cw = int.from_bytes(np.asarray(c, np.uint8).tobytes(), "little")
            aw = int.from_bytes(np.asarray(a, np.int8).tobytes(), "little")
            f.write(f"{(cw << 512) | aw:0256x}\n")
    M, K = f32_w.shape
    beats = K // NE
    with open(os.path.join(tmp, "f32.hex"), "w") as f:
        for r in range(M):
            for j in range(beats):
                ww = int.from_bytes(f32_w[r, j * NE:(j + 1) * NE].astype(np.float32).tobytes(), "little")
                xx = int.from_bytes(f32_x[j * NE:(j + 1) * NE].astype(np.float32).tobytes(), "little")
                f.write(f"{(ww << 128) | xx:064x}\n")
    exe = _compile(["vz_q8_lane.sv", "vz_fp32_lane.sv"], "tb_lanes.sv", tmp)
    p = subprocess.run(["vvp", "-n", exe, f"+Q8={tmp}/q8.hex", f"+NQ8={len(q8_codes)}", f"+F32={tmp}/f32.hex",
                        f"+NROW={M}", f"+BEATS={beats}"], capture_output=True, text=True, timeout=3600)
    q8 = np.array([int(v) for v in re.findall(r"^Q8 \d+ (-?\d+)", p.stdout, re.M)], np.int64)
    f32 = np.array([int(v, 16) for v in re.findall(r"^F32 \d+ ([0-9a-f]+)", p.stdout, re.M)], np.uint32)
    return q8, f32, p.stdout


def run_tb_engine(mem, prog, AW=12):
    """prog: list of 128-bit VZX-H words. Returns (memory after, status dict, stdout)"""
    tmp = tempfile.mkdtemp(prefix="eng_")
    _wmem(os.path.join(tmp, "mem.hex"), mem)
    with open(os.path.join(tmp, "prog.hex"), "w") as f:
        f.write("\n".join(f"{w:032x}" for w in prog) + "\n")
    exe = _compile(["vz_engine.sv", "vz_vpu.sv", "vz_attn.sv", "vz_moe.sv"], "tb_engine.sv", tmp)
    p = subprocess.run(["vvp", "-n", exe, f"+MEM={tmp}/mem.hex", f"+PROG={tmp}/prog.hex", f"+NPROG={len(prog)}",
                        f"+OUT={tmp}/out.hex"], capture_output=True, text=True, timeout=7200)
    line = next(ln for ln in p.stdout.splitlines() if ln.startswith("RESULT"))
    st = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
    return _rmem(os.path.join(tmp, "out.hex")), st, p.stdout


# ------------------------------------------------------------------ VZX -> VZX-H translation (H6 compatibility)
def vzx_to_h(vzx_path, vzm_path, base=0, N=4096):
    """Translate a single-token (T = 1) VZX program to VZX-H for rtl/vz_engine.sv.
    Supported: MAP add / mul / silu_mul / silu / copy, NORM rms (with weight), SROUTE without groups (E <= 1024,
    k <= 31), END. Everything else (EMB, QMV -> QMV tiles, ROPE, KVW, ATT with KV cache, DSP, LATT, MLA, SATT, ...)
    is reported in `unsupported` and NOT translated. Returns dict(prog, mem, reg_addr, unsupported)."""
    sys.path.insert(0, os.path.join(HERE))
    from voidc import vzx
    import vz_import as I
    p = vzx.read(vzx_path)
    _, ents = I.read_vzm(vzm_path)
    byname = {e["name"]: e for e in ents}
    mem = np.zeros(N, np.uint32)
    ptr = [base]

    def alloc(n):
        a = ptr[0]
        ptr[0] += n
        if ptr[0] > N:
            raise ValueError("VZX-H: data memory too small")
        return a

    def const(v):
        a = alloc(1)
        mem[a] = f2b(float(v))
        return a

    def weight(idx):
        w = p["weights"][idx]
        e = byname[w["name"]]
        if e["dtype"] != I.DT_F32:
            raise ValueError(f"{w['name']}: only F32 vectors are loaded into the engine memory")
        with open(vzm_path, "rb") as f:
            f.seek(e["offset"])
            v = np.frombuffer(f.read(e["nbytes"]), np.uint32)
        a = alloc(len(v))
        mem[a:a + len(v)] = v
        return a, len(v)

    raddr = [alloc(r["cols"]) for r in p["regs"]]
    one = const(1.0)
    prog, unsup = [], []
    mapfn = {0: "ADD", 1: "SILU_MUL", 3: "MUL", 4: "SILU"}
    for k, ins in enumerate(p["insts"]):
        op, o, im = ins["op"], ins["o"], ins["imm"]
        if op == "END":
            prog.append(h_ins("END"))
            break
        if op == "MAP":
            n = p["regs"][o[0]]["cols"]
            if im[0] == 2:
                prog.append(h_ins("VPU", sub=VOP["SCALE"], ln=n, a=raddr[o[1]], d=raddr[o[0]], s=one))
            else:
                prog.append(h_ins("VPU", sub=VOP[mapfn[im[0]]], ln=n, a=raddr[o[1]], b=raddr[o[2]] if o[2] != 0xFFFF else 0,
                                  d=raddr[o[0]]))
        elif op == "NORM" and im[1] == 0 and im[0] != 0xFFFFFFFF:
            n = p["regs"][o[1]]["cols"]
            wa, wn = weight(im[0])
            eps = struct.unpack("<d", struct.pack("<II", im[2], im[3]))[0]
            prog.append(h_ins("NORM", ln=n, a=raddr[o[1]], b=wa, d=raddr[o[0]], s=const(eps), x0=const(1.0 / n),
                              x1=alloc(1)))
        elif op == "SROUTE" and (im[3] & 0xFF) <= 1 and p["regs"][o[2]]["cols"] <= 1024 and 0 < im[0] <= 31:
            E = p["regs"][o[2]]["cols"]
            ba = weight(im[1])[0] if im[1] != 0xFFFFFFFF else None
            if ba is None:                     # no bias: a zero vector
                ba = alloc(E)
            sc = alloc(1)
            mem[sc] = im[2]
            norm = (im[3] >> 16) & 1
            prog.append(h_ins("ROUTE", sub=im[0] | 64 | ((0 if norm else 1) << 7), ln=E, a=raddr[o[2]], b=ba,
                              d=raddr[o[1]], x0=raddr[o[0]], x1=alloc(2 * E + 2), s=sc))
        else:
            unsup.append((k, op))
    return dict(prog=prog, mem=mem, reg_addr=raddr, unsupported=unsup, in_reg=p["in_reg"], out_reg=p["out_reg"],
                regs=p["regs"])


# ------------------------------------------------------------------ H7 DMA model + harness
def dma_model(emem, lmem, descs, err_rng, dec_rng, MAXB=16, LAW=12):
    """Bursts exactly as rtl/vz_dma.sv; slave behaviour as rtl/tb/tb_dma.sv (reads return the data with an error
    response inside the error windows; writes inside them are not committed). Returns per-descriptor (err, moved, bursts)."""
    def resp(a):
        return 2 if err_rng[0] <= a < err_rng[1] else 3 if dec_rng[0] <= a < dec_rng[1] else 0
    EWm = len(emem) - 1
    out = []
    for dr, ext, loc, ln in descs:
        if ext & 3:
            out.append((1, 0, 0)); continue
        if ln == 0:
            out.append((2, 0, 0)); continue
        if loc + ln > (1 << LAW):
            out.append((5, 0, 0)); continue
        if ext + 4 * ln > 1 << 32:
            out.append((6, 0, 0)); continue
        ea, la, left, moved, nb_, e = ext, loc, ln, 0, 0, 0
        while left:
            nb = min(left, MAXB, (4096 - (ea & 4095)) // 4)
            nb_ += 1
            rs = [resp(ea + 4 * i) for i in range(nb)]
            for i in range(nb):
                if dr == 0:
                    lmem[la + i] = emem[((ea + 4 * i) >> 2) & EWm]
                elif rs[i] == 0:
                    emem[((ea + 4 * i) >> 2) & EWm] = lmem[la + i]
            bad = [r for r in rs if r]
            if bad:
                e = 4 if bad[0] == 3 else 3
                break
            moved += nb
            ea, la, left = ea + 4 * nb, la + nb, left - nb
        out.append((e, moved, nb_))
    return out


def run_tb_dma(emem, lmem, descs, err_rng, dec_rng, seed=1, mo=False):
    """mo=True: the same testbench and checks on rtl/vz_dma_mo.sv (multiple outstanding reads)."""
    tmp = tempfile.mkdtemp(prefix="dma_")
    _wmem(os.path.join(tmp, "e.hex"), emem)
    _wmem(os.path.join(tmp, "l.hex"), lmem)
    with open(os.path.join(tmp, "d.hex"), "w") as f:
        for dr, ext, loc, ln in descs:
            f.write(f"{(dr << 64) | (ext << 32) | (loc << 16) | ln:020x}\n")
    exe = _compile(["vz_dma_mo.sv" if mo else "vz_dma.sv"], "tb_dma.sv", tmp, defines=("DMA_MO",) if mo else ())
    p = subprocess.run(["vvp", "-n", exe, f"+DESC={tmp}/d.hex", f"+NDESC={len(descs)}", f"+SEED={seed}",
                        f"+ERRLO={err_rng[0]}", f"+ERRHI={err_rng[1]}", f"+DECLO={dec_rng[0]}", f"+DECHI={dec_rng[1]}",
                        f"+EXT={tmp}/e.hex", f"+LOC={tmp}/l.hex", f"+OEXT={tmp}/oe.hex", f"+OLOC={tmp}/ol.hex"],
                       capture_output=True, text=True, timeout=3600)
    res = [tuple(int(v) for v in m) for m in re.findall(r"DESC \d+ err=(\d+) moved=(\d+) bursts=(\d+) cycles=(\d+)", p.stdout)]
    viol = int(re.search(r"violations=(\d+)", p.stdout).group(1))
    return _rmem(os.path.join(tmp, "oe.hex")), _rmem(os.path.join(tmp, "ol.hex")), res, viol, p.stdout


def run_tb_dma_lat(ext_bytes, descs, lat, mo, gap=0):
    """DMA reads from rtl/tb/axi_mem_file.sv with +LAT first-beat latency. descs: (ext, loc, len). Returns
    (local memory, [(err, moved, bursts, cycles, max_outstanding)])."""
    tmp = tempfile.mkdtemp(prefix="dmal_")
    with open(os.path.join(tmp, "e.bin"), "wb") as f:
        f.write(bytes(ext_bytes))
    with open(os.path.join(tmp, "d.hex"), "w") as f:
        for ext, loc, ln in descs:
            f.write(f"{(ext << 32) | (loc << 16) | ln:016x}\n")
    exe = _compile(["vz_dma_mo.sv" if mo else "vz_dma.sv", "tb/axi_mem_file.sv"], "tb_dma_lat.sv", tmp,
                   defines=("DMA_MO",) if mo else ())
    p = subprocess.run(["vvp", "-n", exe, f"+EXT={tmp}/e.bin", f"+DESC={tmp}/d.hex", f"+NDESC={len(descs)}",
                        f"+OLOC={tmp}/ol.hex", f"+LAT={lat}", f"+GAP={gap}"], capture_output=True, text=True, timeout=3600)
    res = [tuple(int(v) for v in m) for m in
           re.findall(r"DESC \d+ err=(\d+) moved=(\d+) bursts=(\d+) cycles=(\d+) max_outstanding=(\d+)", p.stdout)]
    if len(res) != len(descs):
        raise RuntimeError(p.stdout + p.stderr)
    return _rmem(os.path.join(tmp, "ol.hex")), res


# ------------------------------------------------------------------ H8 mesh harness
def run_tb_mesh(X, Y, nper, seed=1, inj=60, ej=70, n_bad=0):
    """random uniform traffic; n_bad flits per node get an out-of-mesh destination. Returns a check report."""
    r = np.random.default_rng(seed)
    N = X * Y
    tmp = tempfile.mkdtemp(prefix="mesh_")
    flits, meta = [], {}
    for n in range(N):
        sx, sy = n % X, n // X
        bad = set(r.choice(nper, n_bad, replace=False).tolist()) if n_bad else set()
        for s in range(nper):
            if s in bad:
                dx, dy = X + int(r.integers(0, 16 - X)), int(r.integers(0, Y))
            else:
                dst = int(r.integers(0, N))
                dx, dy = dst % X, dst // X
            data = int(r.integers(0, 2 ** 32))
            w = (dx << 60) | (dy << 56) | (sx << 52) | (sy << 48) | (s << 32) | data
            flits.append(w)
            meta[(n, s)] = (dx, dy, data, s in bad)
    with open(os.path.join(tmp, "t.hex"), "w") as f:
        f.write("\n".join(f"{w:016x}" for w in flits) + "\n")
    exe = os.path.join(tmp, "sim.vvp")
    subprocess.run(["iverilog", "-g2012", "-I", RTL, f"-Ptb_mesh.X={X}", f"-Ptb_mesh.Y={Y}", "-o", exe,
                    os.path.join(RTL, "vz_mesh.sv"), os.path.join(RTL, "vz_mesh_router.sv"), os.path.join(RTL, "tb", "tb_mesh.sv")],
                   check=True, capture_output=True, text=True)
    p = subprocess.run(["vvp", "-n", exe, f"+TRAF={tmp}/t.hex", f"+NPER={nper}", f"+SEED={seed}", f"+INJ={inj}", f"+EJ={ej}"],
                       capture_output=True, text=True, timeout=3600)
    injc = {(int(a), int(b)): int(c) for a, b, c in re.findall(r"^INJ (\d+) (\d+) (\d+)", p.stdout, re.M)}
    seen, errors, last_seq, lat = set(), [], {}, {}
    for node, fl, cyc in re.findall(r"^EJ (\d+) ([0-9a-f]+) (\d+)", p.stdout, re.M):
        node, w, cyc = int(node), int(fl, 16), int(cyc)
        dx, dy, sx, sy, s, data = w >> 60, (w >> 56) & 15, (w >> 52) & 15, (w >> 48) & 15, (w >> 32) & 0xFFFF, w & 0xFFFFFFFF
        src = sy * X + sx
        if (src, s) in seen:
            errors.append(("duplicate", src, s))
        seen.add((src, s))
        m = meta.get((src, s))
        if m is None or m[:3] != (dx, dy, data) or m[3]:
            errors.append(("corrupt", src, s))
        if node != dy * X + dx:
            errors.append(("wrong node", src, s, node))
        if last_seq.get((src, node), -1) > s:
            errors.append(("order", src, node, s))
        last_seq[(src, node)] = s
        hops = abs(dx - sx) + abs(dy - sy)
        lat.setdefault(hops, []).append(cyc - injc[(src, s)])
    good = sum(1 for v in meta.values() if not v[3])
    st = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", next(ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")))}
    return dict(X=X, Y=Y, flits=N * nper, delivered=len(seen), expected=good, dropped=st["dropped"],
                expected_dropped=N * n_bad, errors=errors[:10], n_errors=len(errors), cycles=st["cycles"],
                min_latency_by_hops={h: min(v) for h, v in sorted(lat.items())},
                mean_latency=float(np.mean([x for v in lat.values() for x in v])))
