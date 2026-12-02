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


def sim(tb, srcs, d, plus):
    exe = os.path.join(d, "sim.vvp")
    subprocess.run(["iverilog", "-g2012", "-o", exe] + [os.path.join(RTL, s) for s in srcs] + [os.path.join(RTL, "tb", tb)],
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
    vals, out = sim("tb_tile.sv", ["vz_qmv_lane.sv", "vz_tile.sv"], d, dict(DIR=d, NW=len(writes), NE=len(exp)))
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


def run_cluster(a, packed, codes, s, m, x, K, blob, M):
    """Rows striped over the tiles (row r -> tile r % tiles), activations broadcast, everything through the NoC."""
    groups = K // GROUP
    xq, sx, xs = quant_act(x)
    rows, nt = a.rows, a.tiles
    d = tempfile.mkdtemp(prefix="vzhdl_")
    pk = []                                    # packets: dest, type, addr, data
    exp = []
    for t in range(nt):
        trows = [r for r in range(rows) if r % nt == t]
        sub = packed[trows]
        for sel, addr, data in tile_vectors(sub, xq, len(trows), groups, 0):
            pk.append((t + 1, 1 if sel == 0 else 2, addr, data))
        pk.append((t + 1, 3, 0, (1 << 40) | (0 << 24) | (len(trows) << 8) | groups))     # CMD QMV wbase 0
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
            f.write(hexw(-(-per_tile[t] // LANES) * groups, 16) + "\n")
    vals, out = sim("tb_cluster.sv", ["vz_qmv_lane.sv", "vz_tile.sv", "vz_noc_ring.sv", "vz_tile_node.sv", "vz_cluster.sv"],
                    d, dict(DIR=d, NP=len(pk), NE=len(exp), NT=nt))
    res = dict(label="HDL SIMULATION (Icarus Verilog), not hardware", testbench="tb_cluster", tiles=nt, rows=rows,
               groups=groups, lanes_per_tile=LANES, packets=len(pk), results=len(exp), pass_=int(vals.get("pass", 0)),
               fail=int(vals.get("fail", -1)), sim_cycles_total=int(vals.get("cycles", 0)),
               sim_cycles_compute=int(vals.get("compute", 0)))
    if blob is not None:
        y_hw = epilogue(dots_all, s, m, sx, xs, rows, groups)
        y_ref = engine_ref(blob, M, K, x, rows)
        res["float_rel_l2_vs_engine"] = float(np.linalg.norm(y_hw - y_ref) / max(np.linalg.norm(y_ref), 1e-30))
    if res["fail"] or res["pass_"] != len(exp):
        print(out[-3000:], file=sys.stderr)
    shutil.rmtree(d, ignore_errors=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tile", "cluster", "random"])
    ap.add_argument("--vzm")
    ap.add_argument("--tensor", default="blk.3.wq")
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--groups", type=int, default=16)
    ap.add_argument("--wbase", type=int, default=0)
    ap.add_argument("--tiles", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cluster", action="store_true", help="random: run through the cluster")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.what == "random" or not a.vzm:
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
        res = (run_cluster if a.cluster else run_tile)(a, packed, codes, s, m, x, K, blob, M)
        res["source"] = f"random codes (seed {a.seed}) incl. extreme values"
    else:
        blob, M, K = load_tensor(a.vzm, a.tensor)
        packed, codes, s, m = q4_unpack(blob, M, K)
        x = real_activation(a.vzm, a.tensor)
        if x.size != K:
            x = x[-K:]
        res = (run_tile if a.what == "tile" else run_cluster)(a, packed, codes, s, m, x, K, blob, M)
        res["source"] = f"{os.path.basename(a.vzm)}:{a.tensor} rows 0..{a.rows - 1}, engine activation"
    res["pass"] = res.pop("pass_")
    print(json.dumps(res))
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        json.dump(res, open(a.json, "w"), indent=1)
    sys.exit(0 if res["fail"] == 0 and res["pass"] == res["results"] else 1)


if __name__ == "__main__":
    main()
