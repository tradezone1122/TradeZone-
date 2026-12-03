#!/usr/bin/env python3
"""VOID ZERO A5: models and harness for the QMV unit (rtl/vz_qmv_unit.sv) and the VZX-H v2 engine (rtl/vz_engine2.sv).

QMV model = src/vz_qgemm.c quant_act (tools/vz_hdl.py quant_act, exact) + the tile epilogue (tools/vz_hdl.py
epilogue_ref, bit-exact with rtl/vz_tile.sv EPI = 1 and src/vz_fpga.c). Device weight image ("repacked once at load",
like the FPGA backend): codes [M][G][32 B], meta [M][G] (f16 scale | f16 min << 16).
Every number here is an HDL-SIMULATION reference; nothing is hardware.
"""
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
    def __init__(self):
        self.parts, self.size = [], 0

    def add(self, b, align=4096):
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


QMV_SRCS = ["vz_tile.sv", "vz_epi_lane.sv", "vz_epi_pipe.sv", "vz_epi_prod.sv", "vz_fadd_pipe.sv", "vz_qmv_lane.sv",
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
