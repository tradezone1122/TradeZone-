"""VOID ZERO PROCESSOR memory-area study: the QMV unit with its tile memories in SRAM macros (rtl/vz_tile.sv MEM = 1)
and hybrid (MEM = 2) against the original flip-flop arrays (MEM = 0) and the device model (tools/vz_a5.py qmv_exec).
HDL-SIM (Icarus). The SRAM macro models (hardware/void_zero_processor/rtl/sram/ihp_sram_models.sv) return junk on
every cycle without a read, so any reliance on output hold or read-during-write shows up as a mismatch.

Checked per scenario: data memory after the run == model bit for bit, error codes equal, and the cycle count, AXI beat
count and tile cycle count IDENTICAL across MEM = 0 / 1 / 2 (cycle-exact equivalence on these runs).
Scenarios: Q4G64 random with 3 row passes, expert index, activation reuse, AXI gaps; long stream (K 2048); error
descriptors; MXFP4 (MXF = 1) including E8M0 edge scales. Sizes: the default unit (LANES 16, BANK_AW 12) and the
VZP-1 study sizes (LANES 2, BANK_AW 8 and 6).
Results -> hardware/void_zero_processor/results/qmv_sram_equivalence.json
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_a5 as A  # noqa: E402
import vz_vpu as V  # noqa: E402

HW = os.path.join(ROOT, "hardware", "void_zero_processor")
RTL = os.path.join(ROOT, "rtl")
HAVE = shutil.which("iverilog") is not None
TMP = tempfile.mkdtemp(prefix="qmvsram_")
REC = {}
SRCS = [os.path.join(RTL, s) for s in A.QMV_SRCS] + [
    os.path.join(HW, "rtl", "sram", "ihp_sram_models.sv"), os.path.join(HW, "rtl", "sram", "vz_sram_1p.sv"),
    os.path.join(HW, "rtl", "tb", "tb_qmv_unit_mem.sv")]
_EXE = {}


def build(mem, lanes, bank_aw, mxf):
    key = (mem, lanes, bank_aw, mxf)
    if key not in _EXE:
        exe = os.path.join(TMP, "sim_%d_%d_%d_%d.vvp" % key)
        P = [f"-Ptb_qmv_unit_mem.{k}={v}" for k, v in dict(MEM=mem, LANES=lanes, BANK_AW=bank_aw, MXF=mxf).items()]
        subprocess.run(["iverilog", "-g2012", "-I", RTL, "-s", "tb_qmv_unit_mem", "-o", exe] + P + SRCS, check=True,
                       capture_output=True, text=True)
        _EXE[key] = exe
    return _EXE[key]


def run(mem_img, descs, ext, mem, lanes, bank_aw, mxf=0, gap=0):
    exe = build(mem, lanes, bank_aw, mxf)
    d = tempfile.mkdtemp(dir=TMP)
    V._wmem(os.path.join(d, "mem.hex"), mem_img)
    args = ["vvp", "-n", exe, f"+MEM={d}/mem.hex", f"+OUT={d}/out.hex", f"+EXT={ext}", f"+GAP={gap}",
            f"+NDESC={len(descs)}"] + [f"+D{i}={x}" for i, x in enumerate(descs)]
    p = subprocess.run(args, capture_output=True, text=True, timeout=7200)
    import re
    res = [{k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", ln)} for ln in p.stdout.splitlines() if ln.startswith("QMV ")]
    if len(res) != len(descs):
        raise AssertionError(p.stdout[-2000:] + p.stderr[-2000:])
    return V._rmem(os.path.join(d, "out.hex")), res


def rand_q4(rng, M, K):
    G = K // 64
    codes = rng.integers(0, 16, (M, G, 64))
    packed = (codes[:, :, :32] | (codes[:, :, 32:] << 4)).astype(np.uint8)
    s = rng.uniform(0.002, 0.05, (M, G)).astype(np.float16)
    m = (-rng.uniform(0.01, 0.4, (M, G))).astype(np.float16)
    meta = s.view(np.uint16).astype(np.uint32) | (m.view(np.uint16).astype(np.uint32) << 16)
    return packed.tobytes(), meta.astype("<u4").tobytes()


def f32w(a):
    return np.asarray(a, np.float32).view(np.uint32)


@unittest.skipUnless(HAVE, "iverilog not installed")
class TestQmvSram(unittest.TestCase):
    def compare(self, name, mem_img, descs, ext, lanes, bank_aw, mxf=0, gaps=(0,), expect_err=None):
        ref = mem_img.copy()
        if expect_err is None:
            extb = A.read_bytes(ext)
            stq = {}
            lim = dict(A.QMV_LIMITS, LANES=lanes, BANK_AW=bank_aw, MXF=mxf)
            for a in descs:
                A.qmv_exec(ref, extb, a, stq, lim)
        rows = {}
        for gap in gaps:
            base = None
            for mem in (0, 1, 2):
                out, res = run(mem_img, descs, ext, mem, lanes, bank_aw, mxf, gap)
                errs = [r["err"] for r in res]
                if expect_err is None:
                    self.assertEqual(errs, [0] * len(descs), f"{name} MEM={mem}")
                    self.assertTrue((out == ref).all(), f"{name}: MEM={mem} != model (gap {gap})")
                else:
                    self.assertEqual(errs, expect_err, f"{name} MEM={mem}")
                sig = [(r["err"], r["cycles"], r["beats"], r["tile_cycles"]) for r in res]
                if base is None:
                    base = (out, sig)
                else:
                    self.assertTrue((out == base[0]).all(), f"{name}: MEM={mem} memory != MEM=0")
                    self.assertEqual(sig, base[1], f"{name}: MEM={mem} cycles / beats differ from MEM=0")
                rows[f"gap{gap}_mem{mem}"] = sig
        REC[name] = dict(lanes=lanes, bank_aw=bank_aw, mxf=mxf, bit_exact_vs_model=expect_err is None,
                         identical_cycles_across_mem=True, runs=rows)

    def scen_q4(self, lanes, bank_aw, name, seed):
        rng = np.random.default_rng(seed)
        M, K = 72, 256
        mats = [rand_q4(rng, M, K) for _ in range(3)]
        img = A.ExtImage()
        coff = [img.add(c) for c, _ in mats]
        moff = [img.add(m) for _, m in mats]
        cst, mst = coff[1] - coff[0], moff[1] - moff[0]
        ext = os.path.join(TMP, name + ".bin")
        img.write(ext)
        mem = np.zeros(1 << 16, np.uint32)
        x = rng.standard_normal(K).astype(np.float32)
        x[7] = 0.0
        mem[1000:1000 + K] = f32w(x)
        mem[50] = 2
        b1, b2 = (32, 48) if lanes == 16 else (32, 16)
        d = [A.qmv_desc(coff[0], moff[0], M, K, 1000, 2001, blk=b1),
             A.qmv_desc(coff[0], moff[0], M, K, 1000, 3003, idx=50, cstride=cst, mstride=mst, reuse=1, blk=b2),
             A.qmv_desc(coff[0], moff[0], M, K, 1000, 4005, idx=50, cstride=cst, mstride=mst,
                        blk=M + 8 if lanes == 16 else 24)]
        da = [100, 120, 140]
        for a, w in zip(da, d):
            mem[a:a + 11] = np.array(w, np.uint32)
        self.compare(name, mem, da, ext, lanes, bank_aw, gaps=(0, 35))

    def test_q4_default_size(self):
        self.scen_q4(16, 12, "q4_passes_index_reuse_L16_BA12", 5)

    def test_q4_vzp1_size(self):
        self.scen_q4(2, 8, "q4_passes_index_reuse_L2_BA8", 7)

    def test_q4_vzp1_bank64(self):
        # reduced weight bank (BANK_AW 6: 64 words per lane) considered for the VZP-1 area budget
        self.scen_q4(2, 6, "q4_passes_index_reuse_L2_BA6", 13)

    def test_long_stream(self):
        rng = np.random.default_rng(9)
        M, K = 64, 2048
        c, m = rand_q4(rng, M, K)
        img = A.ExtImage()
        co, mo = img.add(c), img.add(m)
        ext = os.path.join(TMP, "long.bin")
        img.write(ext)
        mem = np.zeros(1 << 16, np.uint32)
        mem[1000:1000 + K] = f32w(rng.standard_normal(K).astype(np.float32))
        mem[100:111] = np.array(A.qmv_desc(co, mo, M, K, 1000, 5000, blk=M), np.uint32)
        self.compare("q4_long_stream_L16_BA12", mem, [100], ext, 16, 12)

    def test_errors(self):
        rng = np.random.default_rng(6)
        img = A.ExtImage()
        c, m = rand_q4(rng, 16, 64)
        co, mo = img.add(c), img.add(m)
        ext = os.path.join(TMP, "err.bin")
        img.write(ext)
        mem = np.zeros(1 << 16, np.uint32)
        cases = [(A.qmv_desc(co, mo, 16, 100, 0, 500), 1), (A.qmv_desc(co, mo, 16, 64, 0, 500, blk=8), 1),
                 (A.qmv_desc(co + 4, mo, 16, 64, 0, 500), 2), (A.qmv_desc(co + (1 << 20), mo, 16, 64, 0, 500), 3)]
        da = []
        for i, (w, _) in enumerate(cases):
            mem[200 + 16 * i:200 + 16 * i + 11] = np.array(w, np.uint32)
            da.append(200 + 16 * i)
        self.compare("errors_L16_BA12", mem, da, ext, 16, 12, expect_err=[e for _, e in cases])

    def test_mxfp4(self):
        rng = np.random.default_rng(11)
        M, K = 40, 512
        packed = rng.integers(0, 256, (M, K // 2), dtype=np.uint8)
        sc = rng.integers(118, 128, (M, K // 32)).astype(np.uint8)
        flat = sc.reshape(-1)
        flat[:5] = [0, 1, 2, 127, 254]
        c, m = A.mx_device_image(packed, sc)
        img = A.ExtImage()
        co, mo = img.add(c), img.add(m)
        ext = os.path.join(TMP, "mx.bin")
        img.write(ext)
        mem = np.zeros(1 << 16, np.uint32)
        mem[1000:1000 + K] = f32w(rng.standard_normal(K).astype(np.float32))
        mem[100:111] = np.array(A.qmv_desc(co, mo, M, K, 1000, 3000, reuse=2, blk=16), np.uint32)
        mem[120:131] = np.array(A.qmv_desc(co, mo, M, K, 1000, 4000, reuse=3, blk=M), np.uint32)
        self.compare("mxfp4_L2_BA8", mem, [100, 120], ext, 2, 8, mxf=1)

    @classmethod
    def tearDownClass(cls):
        out = os.path.join(HW, "results", "qmv_sram_equivalence.json")
        old = {}
        if os.path.exists(out):
            with open(out) as f:
                old = json.load(f)
        old.update(REC)
        with open(out, "w") as f:
            json.dump(old, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    unittest.main()
