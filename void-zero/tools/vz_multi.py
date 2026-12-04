#!/usr/bin/env python3
"""Q6 multi-engine host helpers: flit encoding (rtl/vz_engine2_node.sv), build / run of rtl/vz_multi_engine2.sv
(rtl/tb/tb_multi_engine2.sv) and a host-side program builder. HDL-SIM only."""
import atexit
import os
import re
import shutil
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RTL = os.path.join(os.path.dirname(HERE), "rtl")
import vz_a5 as A  # noqa: E402

WR, IWL, IWH, START, RD, STAT, COPY, WRD, RDATA, STATR, DONE, CDONE, COPYM, WR2, WRD2 = range(1, 16)
SRCS = [s for s in A.SEQ2_SRCS] + ["vz_mesh_router_vc.sv", "vz_mesh_vc.sv", "vz_engine2_node.sv", "vz_multi_engine2.sv"]


def flit(dx, dy, cmd, vc=1, tag=0, addr=0, d0=0, d1=0, sx=0, sy=0):
    return ((dx & 15) << 124) | ((dy & 15) << 120) | ((vc & 1) << 119) | ((cmd & 15) << 115) | ((sx & 15) << 111) | \
        ((sy & 15) << 107) | ((tag & 0x7FF) << 96) | ((addr & 0xFFFFFFFF) << 64) | ((d0 & 0xFFFFFFFF) << 32) | \
        (d1 & 0xFFFFFFFF)


def fields(f):
    return dict(dx=f >> 124 & 15, dy=f >> 120 & 15, vc=f >> 119 & 1, cmd=f >> 115 & 15, sx=f >> 111 & 15,
                sy=f >> 107 & 15, tag=f >> 96 & 0x7FF, addr=f >> 64 & 0xFFFFFFFF, d0=f >> 32 & 0xFFFFFFFF,
                d1=f & 0xFFFFFFFF)


class Host:
    """script builder. Node of engine e (0-based) = e + 1 -> (x, y) = ((e + 1) % X, (e + 1) // X)."""
    def __init__(self, X=2, Y=2):
        self.X, self.Y, self.ops = X, Y, []

    def xy(self, e):
        return (e + 1) % self.X, (e + 1) // self.X

    def send(self, e, cmd, **kw):
        self.ops.append((1, flit(*self.xy(e), cmd, **kw)))

    def write(self, e, addr, words, two=False):
        """two=True: WR2 flits (two words each; R2), else one WR flit per word"""
        words = [int(w) for w in words]
        i = 0
        while i < len(words):
            if two and i + 1 < len(words):
                self.send(e, WR2, addr=addr + i, d0=words[i + 1], d1=words[i])
                i += 2
            else:
                self.send(e, WR, addr=addr + i, d1=words[i])
                i += 1

    def program(self, e, prog, base=0):
        for i, w in enumerate(prog):
            self.send(e, IWL, d0=(w >> 32) & 0xFFFFFFFF, d1=w & 0xFFFFFFFF)
            self.send(e, IWH, addr=base + i, d0=(w >> 96) & 0xFFFFFFFF, d1=(w >> 64) & 0xFFFFFFFF)

    def start(self, e, pc=0):
        self.send(e, START, addr=pc)

    def read(self, e, addr, n, tag=0):
        for i in range(n):
            self.send(e, RD, addr=addr + i, tag=tag)

    def stat(self, e):
        self.send(e, STAT)

    def copy(self, e, src, n, to, dst, tag=0):
        tx, ty = self.xy(to)
        self.send(e, COPY, addr=src, d0=dst, d1=(tx << 28) | (ty << 24) | n, tag=tag)

    def node(self, e):
        x, y = self.xy(e)
        return y * self.X + x

    def copym(self, e, src, n, tos, dst, tag=0):
        """R2 multicast COPY: engine e sends memory[src .. src + n) to every engine in tos, at dst (node index < 8)"""
        mask = 0
        for t in tos:
            assert self.node(t) < 8
            mask |= 1 << self.node(t)
        self.send(e, COPYM, addr=src, d0=dst, d1=(mask << 24) | n, tag=tag)

    def wait(self, cmd, count):
        self.ops.append((2, (cmd << 32) | count))

    def wait_any(self, count):
        self.ops.append((2, (1 << 36) | count))

    def poll_rx(self, e, words):
        x, y = self.xy(e)
        self.ops.append((3, (x << 124) | (y << 120) | words))


def compile_multi(X=2, Y=2, AW=16, L=16, DMAX=256, IAW=9, QACT_AW=5, QWDW=256, DDW=32, axil=False):
    """axil=True: the R2 AXI4-Lite host bridge testbench (rtl/tb/tb_multi_engine2_axil.sv), same script / results"""
    tb = "tb_multi_engine2_axil" if axil else "tb_multi_engine2"
    extra = ["vz_mesh_host_axil.sv"] if axil else []
    tmp = tempfile.mkdtemp(prefix="multiv_")
    atexit.register(shutil.rmtree, tmp, True)
    subprocess.run(["verilator", "--binary", "--timing", "-j", "4", "-O3", "-Wno-fatal", "-Wno-lint", "-Wno-style",
                    "-Wno-TIMESCALEMOD", "-I" + RTL, "--top-module", tb, f"-GX={X}", f"-GY={Y}",
                    f"-GAW={AW}", f"-GL={L}", f"-GDMAX={DMAX}", f"-GIAW={IAW}", f"-GQACT_AW={QACT_AW}",
                    f"-GQWDW={QWDW}", f"-GDDW={DDW}", "-Mdir", tmp, "-o", "sim"] +
                   [os.path.join(RTL, s) for s in SRCS + extra] + [os.path.join(RTL, "tb", tb + ".sv")],
                   check=True, capture_output=True, text=True)
    return os.path.join(tmp, "sim")


def run_multi(exe, host, ext_path, maxcyc=50000000, lat=0, gap=0, dbg=False):
    """returns (received flits [(cycle, fields)], DMA writes, RESULT dict, engine lines, stdout)"""
    tmp = tempfile.mkdtemp(prefix="multir_")
    try:
        with open(os.path.join(tmp, "s.txt"), "w") as f:
            for op, a in host.ops:
                f.write(f"{op} {a:032x}\n")
        p = subprocess.run([exe, f"+SCRIPT={tmp}/s.txt", f"+LOG={tmp}/log.txt", f"+WOUT={tmp}/w.txt",
                            f"+EXT={ext_path}", f"+EXTSIZE={os.path.getsize(ext_path)}", f"+MAXCYC={maxcyc}",
                            f"+LAT={lat}", f"+GAP={gap}"] + (["+DBG"] if dbg else []), capture_output=True, text=True, timeout=4 * 3600)
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")), None)
        if line is None:
            raise RuntimeError("multi-engine simulation failed:\n" + p.stdout[-3000:] + p.stderr[-3000:])
        res = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
        eng = [{k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", ln)} for ln in p.stdout.splitlines()
               if ln.startswith("ENGINE")]
        with open(os.path.join(tmp, "log.txt")) as f:
            rx = [(int(c), fields(int(h, 16))) for c, h in (ln.split() for ln in f if ln.strip())]
        with open(os.path.join(tmp, "w.txt")) as f:
            wr = [ln.split() for ln in f if ln.strip()]
        return rx, wr, res, eng, p.stdout
    finally:
        shutil.rmtree(tmp, True)
