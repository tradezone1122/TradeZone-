#!/usr/bin/env python3
"""VOID ZERO — RTL verification and the HDL-SIMULATION backend path (phase 17).

The RTL (rtl/*.sv) computes exact integer Q4G64 group dot products. This tool
  * extracts real weight blobs from a VZM file and real activations (engine dump points), quantises the activations
    exactly like src/vz_qgemm.c (quant_act), and writes test vectors;
  * runs the testbenches with Icarus Verilog (or the cluster testbench through the NoC);
  * checks the integer results BIT-EXACTLY against an independent numpy computation;
  * applies the float epilogue  y = sum_g dot*s*sx + m*xs  on the host and compares with the engine's own kernel
    (vz_matmul_blob) — the RTL is not the float kernel, so this comparison is reported as a relative error.
Every number this tool prints is labelled HDL SIMULATION (cycle counts are RTL simulation cycles, not hardware).

    python3 tools/vz_hdl.py tile    --vzm olmoe-1b-7b-q4.vzm --tensor blk.3.wq --rows 128
    python3 tools/vz_hdl.py cluster --vzm olmoe-1b-7b-q4.vzm --tensor blk.3.exp.5.w_down --rows 96 --tiles 4
    python3 tools/vz_hdl.py random  --rows 64 --groups 16
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RTL = os.path.join(ROOT, "rtl")
sys.path.insert(0, HERE)
GROUP = 64
LANES = 4          # must match the testbench parameters
BANK_AW, OUT_AW, ACT_AW = 11, 10, 6


# ------------------------------------------------------------------ data
def q4_unpack(blob, M, K):
    G = K // GROUP
    nw = M * K // 2
    pad = lambda n: (n + 63) // 64 * 64  # noqa: E731
    packed = np.frombuffer(blob, np.uint8, nw).reshape(M, G, 32)
    s = np.frombuffer(blob, np.float16, M * G, pad(nw)).reshape(M, G).astype(np.float32)
    m = np.frombuffer(blob, np.float16, M * G, pad(nw) + pad(M * G * 2)).reshape(M, G).astype(np.float32)
    codes = np.concatenate([packed & 15, packed >> 4], axis=2)          # [M, G, 64]: code j | code j+32
    return packed, codes, s, m


def quant_act(x):
    """Exactly src/vz_qgemm.c quant_act in float32 (lrintf = round half to even = np.rint)."""
    g = x.astype(np.float32).reshape(-1, GROUP)
    mx = np.abs(g).max(axis=1)
    s = np.where(mx > 0, mx / np.float32(127), np.float32(1)).astype(np.float32)
    inv = (np.float32(1) / s).astype(np.float32)
    q = np.rint((g * inv[:, None]).astype(np.float32)).astype(np.int32)
    sx = np.where(mx > 0, s, np.float32(0)).astype(np.float32)
    xs = (sx * q.sum(axis=1).astype(np.float32)).astype(np.float32)
    return q.astype(np.int8), sx, xs


def load_tensor(vzm, name):
    import vz_import as I
    _, ents = I.read_vzm(vzm)
    e = next(e for e in ents if e["name"] == name)
    if e["dtype"] != 2:
        sys.exit(f"{name} is not Q4")
    with open(vzm, "rb") as f:
        f.seek(e["offset"])
        blob = f.read(e["nbytes"])
    return blob, e["shape"][0], e["shape"][1]


def real_activation(vzm, tensor, tokens=(510, 2061, 8473, 13)):
    """The input the engine really feeds to `tensor` for the last of `tokens` (dump points of src/vz_llm.c)."""
    import vz_lib
    lay = int(tensor.split(".")[1])
    want = "attn_norm" if tensor.endswith((".wq", ".wk", ".wv")) else ("attn_ctx" if tensor.endswith(".wo") else None)
    m = vz_lib.Model(vzm, mode=vz_lib.MODE_STREAM, max_seq=16)
    m.set_expert_parallel(False)
    got = {}

    def cb(name, layer, data, n, user):
        nm = name.decode()
        if want and nm == want and layer == lay:
            got["x"] = np.ctypeslib.as_array(data, shape=(n,)).copy()
        if want is None and nm == ("exp_h" if tensor.endswith("w_down") else "exp_x") and layer // 1024 == lay:
            got.setdefault(layer % 1024, np.ctypeslib.as_array(data, shape=(n,)).copy())

    fn = vz_lib.DUMP_FN(cb)
    m.L.vz_llm_set_dump(m.ptr, fn, None)
    m.forward(list(tokens), 0)
    m.L.vz_llm_set_dump(m.ptr, vz_lib.DUMP_FN(), None)
    m.close()
    if want:
        return got["x"]
    e = int(tensor.split(".")[3])
    if e not in got:
        sys.exit(f"expert {e} of layer {lay} was not routed for these tokens; routed: {sorted(got)}")
    return got[e]


# ------------------------------------------------------------------ fp32 reference of rtl/vz_fp32.svh
# IEEE binary32, round to nearest even (numpy float32 arithmetic) + flush-to-zero of subnormal inputs and results.
F32_MIN = np.float32(2.0 ** -126)


def _ftz(v):
    v = np.asarray(v, np.float32)
    return np.where(np.abs(v) < F32_MIN, np.copysign(np.float32(0), v), v).astype(np.float32)


def fp_mul(a, b):
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return _ftz(_ftz(a) * _ftz(b))


def fp_add(a, b):
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return _ftz(_ftz(a) + _ftz(b))


def epilogue_ref(dots, s, m, sx, xs):
    """Bit-exact model of the tile epilogue (rtl/vz_tile.sv, EPI=1), one fp32 value per row:
         acc = sum_g fp_mul(f32(dot_g), fp_mul(s_g, sx_g))     sequential, group 0 first
         off = sum_g fp_mul(m_g, xs_g)                          sequential
         y   = fp_add(acc, off)"""
    rows, groups = dots.shape
    d = dots.astype(np.float32)                                    # exact: |dot| < 2^24
    t = fp_mul(d, fp_mul(s[:rows, :groups].astype(np.float32), sx[None, :groups]))
    q = fp_mul(m[:rows, :groups].astype(np.float32), xs[None, :groups])
    acc, off = t[:, 0].copy(), q[:, 0].copy()
    for g in range(1, groups):
        acc = fp_add(acc, t[:, g])
        off = fp_add(off, q[:, g])
    return fp_add(acc, off)


def f32_bits(v):
    return np.asarray(v, np.float32).view(np.uint32)


def run_fp(a):
    """random + edge-case vectors through rtl/tb/tb_fp.sv, compared bit-exactly with the numpy reference"""
    rng = np.random.default_rng(a.seed)
    n = a.rows * 100
    def rnd(k, lo=-40, hi=40):
        mant = rng.uniform(1, 2, k) * rng.choice([-1, 1], k)
        return (mant * 2.0 ** rng.integers(lo, hi, k)).astype(np.float32)
    A, B = rnd(n), rnd(n)
    B[: n // 4] = (A[: n // 4] * rng.uniform(-1.001, -0.999, n // 4)).astype(np.float32)    # cancellation
    B[n // 4: n // 2] = (A[n // 4: n // 2] * 2.0 ** -rng.integers(20, 30, n // 4)).astype(np.float32)  # alignment
    A[:8] = [0, -0.0, 1, 1, 3, 2.0 ** -125, 1e38, 1.5]
    B[:8] = [0, -0.0, -1, 2.0 ** -24, 2.0 ** -24 * 3, 2.0 ** -2, 10, 2.0 ** -23]
    ties = np.float32(1) + np.float32(2.0 ** -23) * rng.integers(0, 1 << 22, 64).astype(np.float32)
    A = np.concatenate([A, ties]); B = np.concatenate([B, np.full(64, 2.0 ** -24, np.float32)])
    h = rng.integers(0, 1 << 16, 2000).astype(np.uint16)
    h = h[(h & 0x7C00) != 0x7C00]                                     # finite f16 (subnormals included)
    ints = np.concatenate([rng.integers(-121920, 121921, 2000), [0, 1, -1, 121920, -121920, (1 << 23) + 1]])
    lines, ref = [], []
    for op, fn in ((0, fp_mul), (1, fp_add), (4, fp_add)):          # op 4: the 3-stage pipelined adder (H1.1)
        r = f32_bits(fn(A, B))
        for x, y, z in zip(f32_bits(A), f32_bits(B), r):
            lines.append(f"{op} {x:08x} {y:08x}"); ref.append(int(z))
    for x in h:
        lines.append(f"2 {int(x):08x} 0"); ref.append(int(f32_bits(np.float16(0).__class__(np.uint16(x).view(np.float16)).astype(np.float32))))
    for x in ints:
        lines.append(f"3 {int(x) & 0xFFFFFFFF:08x} 0"); ref.append(int(f32_bits(np.float32(x))))
    d = tempfile.mkdtemp(prefix="vzfp_")
    fin = os.path.join(d, "fp_in.txt")
    open(fin, "w").write("\n".join(lines) + "\n")
    exe = os.path.join(d, "fp.vvp")
    subprocess.run(["iverilog", "-g2012", "-I", RTL, "-o", exe, os.path.join(RTL, "tb", "tb_fp.sv")], check=True,
                   capture_output=True, text=True)
    out = subprocess.run(["vvp", "-n", exe, f"+IN={fin}"], capture_output=True, text=True, timeout=3600).stdout
    got = [int(ln.split()[1], 16) for ln in out.splitlines() if ln.startswith("R ")]
    names = ["mul", "add", "f16", "i2f", "add3"]
    bad = [(names[int(lines[i][0])], lines[i], f"{got[i]:08x}", f"{ref[i]:08x}") for i in range(min(len(got), len(ref)))
           if got[i] != ref[i]]
    shutil.rmtree(d, ignore_errors=True)
    res = dict(label="HDL SIMULATION (Icarus Verilog), not hardware", testbench="tb_fp", results=len(ref),
               pass_=len(ref) - len(bad) if len(got) == len(ref) else 0, fail=len(bad) + abs(len(got) - len(ref)),
               mismatches=bad[:10])
    return res


# ------------------------------------------------------------------ vectors
def hexw(v, bits):
    return format(int(v) & ((1 << bits) - 1), f"0{(bits + 3) // 4}x")


def tile_vectors(packed, xq, rows, groups, wbase):
    """writes (sel, addr, data int), cmd, expected list of (addr, dot) for one tile."""
    writes = []
    for r in range(rows):
        lane, rb = r % LANES, r // LANES
        for g in range(groups):
            word = wbase + rb * groups + g
            writes.append((0, (lane << BANK_AW) | word, int.from_bytes(packed[r, g].tobytes(), "little")))
    for g in range(groups):
        writes.append((1, g, int.from_bytes(xq[g].tobytes(), "little")))
    return writes


def expected_dots(codes, xq, rows, groups):
    d = np.einsum("rgk,gk->rg", codes[:rows, :groups].astype(np.int64), xq[:groups].astype(np.int64))
    exp = []
    for r in range(rows):
        lane, rb = r % LANES, r // LANES
        for g in range(groups):
            exp.append(((lane << OUT_AW) | (rb * groups + g), int(d[r, g])))
    return d, exp


def write_tile_files(d, writes, cmd, exp):
    with open(os.path.join(d, "writes.hex"), "w") as f:
        for sel, addr, data in writes:
            f.write(hexw(sel, 4) + hexw(addr, 16) + hexw(data, 512) + "\n")
    op, wbase, rows, groups = cmd
    with open(os.path.join(d, "cmd.hex"), "w") as f:
        f.write(hexw(op, 4) + hexw(wbase, 16) + hexw(rows, 16) + hexw(groups, 8) + "\n")
    with open(os.path.join(d, "expect.hex"), "w") as f:
        for a, v in exp:
            f.write(hexw(a, 16) + hexw(v, 32) + "\n")


def sim(tb, srcs, d, plus, params=None):
    exe = os.path.join(d, "sim.vvp")
    P = [f"-P{k}={v}" for k, v in (params or {}).items()]
    subprocess.run(["iverilog", "-g2012", "-I", RTL, "-o", exe] + P + [os.path.join(RTL, s) for s in srcs] + [os.path.join(RTL, "tb", tb)],
                   check=True, capture_output=True, text=True)
    p = subprocess.run(["vvp", "-n", exe] + [f"+{k}={v}" for k, v in plus.items()], capture_output=True, text=True,
                       timeout=3600)
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")), "RESULT none")
    vals = dict(re.findall(r"(\w+)=([\d/]+)", line))
    return vals, p.stdout


def epilogue(dots, s, m, sx, xs, rows, groups):
    """Host float epilogue on the RTL's integer dots (same terms as the engine; summation order differs)."""
    return (dots.astype(np.float64) * (s[:rows, :groups] * sx[None, :groups]) + m[:rows, :groups] * xs[None, :groups]).sum(axis=1)


def engine_ref(blob, M, K, x, rows):
    import ctypes as C
    import vz_lib
    L = vz_lib.lib()
    y = np.zeros(M, np.float32)
    xx = np.ascontiguousarray(x, np.float32)
    L.vz_matmul_blob(2, blob, M, K, xx.ctypes.data_as(C.POINTER(C.c_float)), 1, y.ctypes.data_as(C.POINTER(C.c_float)))
    return y[:rows]


# ------------------------------------------------------------------ commands
def run_tile(a, packed, codes, s, m, x, K, blob, M):
    groups = K // GROUP
    xq, sx, xs = quant_act(x)
    rows = a.rows
    d = tempfile.mkdtemp(prefix="vzhdl_")
    writes = tile_vectors(packed, xq, rows, groups, a.wbase)
    dots, exp = expected_dots(codes, xq, rows, groups)
    write_tile_files(d, writes, (1, a.wbase, rows, groups), exp)
    vals, out = sim("tb_tile.sv", ["vz_qmv_lane.sv", "vz_mx_lane.sv", "vz_epi_lane.sv", "vz_fadd_pipe.sv", "vz_epi_prod.sv", "vz_epi_pipe.sv", "vz_tile.sv"], d, dict(DIR=d, NW=len(writes), NE=len(exp)))
    res = dict(label="HDL SIMULATION (Icarus Verilog), not hardware", testbench="tb_tile", rows=rows, groups=groups,
               lanes=LANES, results=len(exp), pass_=int(vals.get("pass", 0)), fail=int(vals.get("fail", -1)),
               sim_cycles=int(vals.get("cycles", 0)), errtests=vals.get("errtests", "0/0"))
    res["cycles_ideal"] = -(-rows // LANES) * groups
    res["errtest_failures"] = [ln for ln in out.splitlines() if ln.startswith("ERRTEST FAIL")]
    if blob is not None:
        y_hw = epilogue(dots, s, m, sx, xs, rows, groups)
        y_ref = engine_ref(blob, M, K, x, rows)
        res["float_rel_l2_vs_engine"] = float(np.linalg.norm(y_hw - y_ref) / max(np.linalg.norm(y_ref), 1e-30))
        res["float_max_abs_vs_engine"] = float(np.abs(y_hw - y_ref).max())
    if res["fail"] or res["pass_"] != len(exp):
        print(out[-2000:], file=sys.stderr)
    shutil.rmtree(d, ignore_errors=True)
    return res


def run_tile_epi(a, packed, codes, s, m, x, K, blob, M):
    """EPI = 1: scales/mins and sx/xs are written to the tile, which returns one fp32 value per row.
    Compared BIT-EXACTLY with epilogue_ref (the specified VOID order), and as a relative error with the engine's
    AVX-512 kernel (different summation order / FMA) and with a float64 evaluation of the same quantised terms."""
    groups = K // GROUP
    xq, sx, xs = quant_act(x)
    rows = a.rows
    d = tempfile.mkdtemp(prefix="vzhdl_")
    writes = tile_vectors(packed, xq, rows, groups, a.wbase)
    sb = s.astype(np.float16).view(np.uint16).astype(np.int64)
    mb = m.astype(np.float16).view(np.uint16).astype(np.int64)
    for r in range(rows):
        lane, rb = r % LANES, r // LANES
        for g in range(groups):
            word = a.wbase + rb * groups + g
            writes.append((2, (lane << BANK_AW) | word, int(sb[r, g]) | (int(mb[r, g]) << 16)))
    for g in range(groups):
        writes.append((3, g, int(f32_bits(sx[g])) | (int(f32_bits(xs[g])) << 32)))
    dots, _ = expected_dots(codes, xq, rows, groups)
    y = epilogue_ref(dots, s, m, sx, xs)
    exp = [(((r % LANES) << OUT_AW) | (r // LANES), int(f32_bits(y[r]))) for r in range(rows)]
    write_tile_files(d, writes, (1, a.wbase, rows, groups), exp)
    epi = getattr(a, "epi_mode", 1)
    plus = dict(DIR=d, NW=len(writes), NE=len(exp), STALL=getattr(a, "stall", 0), SEED=a.seed + 1,
                RSTTEST=int(getattr(a, "rsttest", False)))
    srcs = ["vz_qmv_lane.sv", "vz_mx_lane.sv", "vz_epi_lane.sv", "vz_fadd_pipe.sv", "vz_epi_prod.sv", "vz_epi_pipe.sv", "vz_tile.sv"]
    tb = "tb_tile_epi"
    if getattr(a, "axi", False):                 # H1.3: through the AXI board wrapper only
        tb = "tb_axi_tile"
        srcs.append("vz_axi_tile.sv")
        plus.update(GAP=a.gap, BP=a.bp, HOLD=int(a.hold))
    vals, out = sim(tb + ".sv", srcs, d, plus, params={tb + ".EPI": epi})
    if tb == "tb_axi_tile":
        vals["errtests"] = vals.get("checks", "0/0")
    res = dict(label="HDL SIMULATION (Icarus Verilog), not hardware", testbench=tb, epilogue="on-tile fp32",
               epi_mode=epi, epilogue_unit="vz_epi_pipe (pipelined, row-interleaved)" if epi == 2 else "vz_epi_lane",
               stall_pct=plus["STALL"], reset_test=bool(plus["RSTTEST"]),
               rows=rows, groups=groups, lanes=LANES, results=len(exp), pass_=int(vals.get("pass", 0)),
               fail=int(vals.get("fail", -1)), sim_cycles=int(vals.get("cycles", 0)), errtests=vals.get("errtests", "0/0"))
    rbc = -(-rows // LANES)
    res["cycles_ideal"] = rbc * groups if epi != 2 else -(-rbc // 3) * 3 * groups
    res["stalled_cycles"] = int((re.findall(r"STALLED cycles=(\d+)", out) or ["0"])[0])
    res["result_words"] = rows
    res["result_words_without_epilogue"] = rows * groups
    res["errtest_failures"] = [ln for ln in out.splitlines() if ln.startswith(("ERRTEST FAIL", "CHECK FAIL"))]
    if tb == "tb_axi_tile":
        res.update(load_gap_pct=a.gap, result_backpressure_pct=a.bp, hold=bool(a.hold))
    y64 = (dots.astype(np.float64) * (s[:rows, :groups].astype(np.float64) * sx[None, :groups])
           + m[:rows, :groups].astype(np.float64) * xs[None, :groups]).sum(axis=1)
    res["rel_l2_vs_float64_same_terms"] = float(np.linalg.norm(y - y64) / max(np.linalg.norm(y64), 1e-30))
    if blob is not None:
        y_ref = engine_ref(blob, M, K, x, rows)
        res["float_rel_l2_vs_engine"] = float(np.linalg.norm(y - y_ref) / max(np.linalg.norm(y_ref), 1e-30))
        res["float_max_abs_vs_engine"] = float(np.abs(y - y_ref).max())
        res["engine_rel_l2_vs_float64_same_terms"] = float(np.linalg.norm(y_ref - y64) / max(np.linalg.norm(y64), 1e-30))
    if res["fail"] or res["pass_"] != len(exp):
        print(out[-2000:], file=sys.stderr)
    shutil.rmtree(d, ignore_errors=True)
    return res


def run_cluster(a, packed, codes, s, m, x, K, blob, M):
    """Rows striped over the tiles (row r -> tile r % tiles), activations broadcast, everything through the NoC.
    --epi (H1.2): the tiles run the on-tile epilogue (EPI = --epi-mode); scale/min (type 7) and sx/xs (type 8) travel as
    packets, each tile returns ONE fp32 value per row, compared bit-exactly with epilogue_ref."""
    groups = K // GROUP
    xq, sx, xs = quant_act(x)
    rows, nt = a.rows, a.tiles
    epi = getattr(a, "epi_mode", 1) if getattr(a, "epi", False) else 0
    if epi:
        dots_e, _ = expected_dots(codes, xq, rows, groups)
        y_e = epilogue_ref(dots_e, s, m, sx, xs)
        sb = s.astype(np.float16).view(np.uint16).astype(np.int64)
        mb = m.astype(np.float16).view(np.uint16).astype(np.int64)
    d = tempfile.mkdtemp(prefix="vzhdl_")
    pk = []                                    # packets: dest, type, addr, data
    exp = []
    for t in range(nt):
        trows = [r for r in range(rows) if r % nt == t]
        sub = packed[trows]
        for sel, addr, data in tile_vectors(sub, xq, len(trows), groups, 0):
            pk.append((t + 1, 1 if sel == 0 else 2, addr, data))
        if epi:
            for j, r in enumerate(trows):
                for g in range(groups):
                    pk.append((t + 1, 7, ((j % LANES) << BANK_AW) | ((j // LANES) * groups + g),
                               int(sb[r, g]) | (int(mb[r, g]) << 16)))
            for g in range(groups):
                pk.append((t + 1, 8, g, int(f32_bits(sx[g])) | (int(f32_bits(xs[g])) << 32)))
        pk.append((t + 1, 3, 0, (1 << 40) | (0 << 24) | (len(trows) << 8) | groups))     # CMD QMV wbase 0
        if epi:
            exp += [(t + 1, ((j % LANES) << OUT_AW) | (j // LANES), int(f32_bits(y_e[r]))) for j, r in enumerate(trows)]
        else:
            _, e = expected_dots(codes[trows], xq, len(trows), groups)
            exp += [(t + 1, ad, v) for ad, v in e]
    dots_all, _ = expected_dots(codes, xq, rows, groups)
    with open(os.path.join(d, "packets.hex"), "w") as f:
        for dest, typ, addr, data in pk:
            f.write(hexw(dest, 4) + hexw(typ, 4) + hexw(addr, 32) + hexw(data, 512) + "\n")
    with open(os.path.join(d, "expect.hex"), "w") as f:
        for src, ad, v in exp:
            f.write(hexw(src, 4) + hexw(ad, 32) + hexw(v, 32) + "\n")
    per_tile = [sum(1 for r in range(rows) if r % nt == t) for t in range(nt)]
    with open(os.path.join(d, "rdbk.hex"), "w") as f:
        for t in range(nt):
            f.write(hexw(-(-per_tile[t] // LANES) * (1 if epi else groups), 16) + "\n")
    vals, out = sim("tb_cluster.sv", ["vz_qmv_lane.sv", "vz_mx_lane.sv", "vz_epi_lane.sv", "vz_fadd_pipe.sv", "vz_epi_prod.sv", "vz_epi_pipe.sv", "vz_tile.sv", "vz_noc_ring.sv", "vz_tile_node.sv", "vz_cluster.sv"],
                    d, dict(DIR=d, NP=len(pk), NE=len(exp), NT=nt), params={"tb_cluster.EPI": epi})
    res = dict(label="HDL SIMULATION (Icarus Verilog), not hardware", testbench="tb_cluster", tiles=nt, rows=rows,
               groups=groups, lanes_per_tile=LANES, packets=len(pk), results=len(exp), pass_=int(vals.get("pass", 0)),
               fail=int(vals.get("fail", -1)), sim_cycles_total=int(vals.get("cycles", 0)),
               sim_cycles_compute=int(vals.get("compute", 0)), epi_mode=epi,
               result_packets=sum(-(-n // LANES) * LANES * (1 if epi else groups) for n in per_tile))
    if epi:
        res["result_packets_without_epilogue"] = sum(-(-n // LANES) * LANES * groups for n in per_tile)
    if blob is not None and epi:
        y_ref = engine_ref(blob, M, K, x, rows)
        res["float_rel_l2_vs_engine"] = float(np.linalg.norm(y_e - y_ref) / max(np.linalg.norm(y_ref), 1e-30))
    elif blob is not None:
        y_hw = epilogue(dots_all, s, m, sx, xs, rows, groups)
        y_ref = engine_ref(blob, M, K, x, rows)
        res["float_rel_l2_vs_engine"] = float(np.linalg.norm(y_hw - y_ref) / max(np.linalg.norm(y_ref), 1e-30))
    if res["fail"] or res["pass_"] != len(exp):
        print(out[-3000:], file=sys.stderr)
    shutil.rmtree(d, ignore_errors=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tile", "cluster", "random", "fp"])
    ap.add_argument("--vzm")
    ap.add_argument("--tensor", default="blk.3.wq")
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--groups", type=int, default=16)
    ap.add_argument("--wbase", type=int, default=0)
    ap.add_argument("--tiles", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cluster", action="store_true", help="random: run through the cluster")
    ap.add_argument("--epi", action="store_true", help="tile with the on-tile fp32 epilogue (EPI = 1)")
    ap.add_argument("--epi-mode", type=int, default=1, choices=[1, 2],
                    help="with --epi: 1 = vz_epi_lane, 2 = pipelined row-interleaved vz_epi_pipe (H1.1)")
    ap.add_argument("--stall", type=int, default=0, help="with --epi: random stall on this %% of cycles")
    ap.add_argument("--rsttest", action="store_true", help="with --epi: reset during a running QMV, then re-run")
    ap.add_argument("--axi", action="store_true", help="with --epi: drive the tile through the AXI wrapper (H1.3)")
    ap.add_argument("--gap", type=int, default=0, help="--axi: idle cycles on the load stream (%%)")
    ap.add_argument("--bp", type=int, default=0, help="--axi: result-stream backpressure (%% of cycles tready = 0)")
    ap.add_argument("--hold", action="store_true", help="--axi: HOLD register set for 40 cycles during the QMV")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.what == "fp":
        res = run_fp(a)
        res["source"] = f"random fp32 / f16 / int vectors (seed {a.seed}) incl. ties, cancellation, signed zeros"
    elif a.what == "random" or not a.vzm:
        rng = np.random.default_rng(a.seed)
        K = a.groups * GROUP
        M = a.rows
        codes = rng.integers(0, 16, (M, a.groups, GROUP), dtype=np.uint8)
        codes[0] = 15                                        # extremes
        packed = (codes[:, :, :32] | (codes[:, :, 32:] << 4)).astype(np.uint8)
        x = rng.standard_normal(K).astype(np.float32)
        x[:GROUP] = -1.0                                     # group 0 all -127
        s = m = None
        blob = None
        if a.epi:                                            # random f16 scales (incl. f16 subnormals) and mins
            s = (rng.uniform(0.5, 2, (M, a.groups)) * 2.0 ** rng.integers(-16, 0, (M, a.groups))).astype(np.float16)
            s[0, 0] = np.float16(2.0 ** -20)
            m = (-rng.uniform(0, 8, (M, a.groups)) * s.astype(np.float32)).astype(np.float16)
            s, m = s.astype(np.float32), m.astype(np.float32)
            x[GROUP:2 * GROUP] = 0                           # group 1 all zero: sx = 0
        runner = run_cluster if a.cluster else (run_tile_epi if a.epi else run_tile)
        res = runner(a, packed, codes, s, m, x, K, blob, M)
        res["source"] = f"random codes (seed {a.seed}) incl. extreme values"
    else:
        blob, M, K = load_tensor(a.vzm, a.tensor)
        packed, codes, s, m = q4_unpack(blob, M, K)
        x = real_activation(a.vzm, a.tensor)
        if x.size != K:
            x = x[-K:]
        runner = run_cluster if a.what == "cluster" else (run_tile_epi if a.epi else run_tile)
        res = runner(a, packed, codes, s, m, x, K, blob, M)
        res["source"] = f"{os.path.basename(a.vzm)}:{a.tensor} rows 0..{a.rows - 1}, engine activation"
    res["pass"] = res.pop("pass_")
    print(json.dumps(res))
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        json.dump(res, open(a.json, "w"), indent=1)
    sys.exit(0 if res["fail"] == 0 and res["pass"] == res["results"] else 1)


if __name__ == "__main__":
    main()
