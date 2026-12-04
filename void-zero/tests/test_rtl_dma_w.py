#!/usr/bin/env python3
"""A4 (general DMA): rtl/vz_dma_w.sv in rtl/vz_engine2.sv with DDW = 256 (8 words per AXI beat), HDL simulation
(Verilator, Icarus fallback). Labels: HDL-SIM (cycles, no frequency, testbench memory model, not hardware).

Checks (every result compared with tools/vz_a5.py seq2_exec, the same bit-exact device model the default build uses):
  * random DMAD transfers, both directions: external byte offsets at every word position inside a 32-byte beat, lengths
    1 .. 3,000 words (partial first and last beats), local addresses at any word, transfers crossing 4 KB boundaries,
    AXI latency 0 / 100 and random backpressure: local memory bit-exact, external writes (strobed words only) equal;
  * indexed DMAD (embedding row gather) and the full mixed program of tests/test_rtl_a5.py (every instruction) on the
    DDW = 256 build: memory, VPU cycles and DMA writes == model;
  * errors unchanged: 14 + dma_err 1 (unaligned), 4 (DECERR beyond the image), 64 K window (14, 0);
  * throughput: 4,096 words read and written at AXI latency 0 and 100 — bytes / DMA cycle of the 32-bit default,
    DDW 256 and DDW 512 builds. A4 gate (>= 32 B / cycle) checked on DDW 512: a 256-bit beat is 32 B, so DDW 256 can
    only approach it (its figure is reported as measured).
Results: results/a_items/dma_w.json.        python3 tests/test_rtl_dma_w.py
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import vz_a5 as A  # noqa: E402
import test_rtl_a5 as T  # noqa: E402

HAVE = shutil.which("verilator") is not None or shutil.which("iverilog") is not None
REC = {}
TMP = tempfile.mkdtemp(prefix="dmaw_")
RES = os.path.join(ROOT, "results", "a_items", "dma_w.json")


def save():
    os.makedirs(os.path.dirname(RES), exist_ok=True)
    old = {}
    if os.path.exists(RES):
        with open(RES) as f:
            old = json.load(f)
    old.update(REC)
    old["label"] = "HDL-SIM (Verilator); AXI memory = testbench model with +LAT cycles of latency; no frequency claimed"
    with open(RES, "w") as f:
        json.dump(old, f, indent=1)


@unittest.skipUnless(HAVE, "no HDL simulator")
class TestEngine2WideDma(unittest.TestCase):
    AW, L, DMAX = 17, 16, 256

    @classmethod
    def setUpClass(cls):
        cls.exe = A.compile_engine2(cls.AW, cls.L, cls.DMAX, DDW=256)
        rng = np.random.default_rng(31)
        cls.data = rng.integers(0, 1 << 32, 40000, dtype=np.uint64).astype(np.uint32)
        cls.ext = os.path.join(TMP, "ext.bin")
        with open(cls.ext, "wb") as f:
            f.write(cls.data.tobytes())                      # 160,000 B: a multiple of the 32-byte beat
        cls.extb = A.read_bytes(cls.ext)

    @classmethod
    def tearDownClass(cls):
        save()

    def both(self, mem, prog, ddw=256, exe=None, **kw):
        ref = mem.copy()
        m = A.seq2_exec(ref, prog, self.extb, L=self.L, DMAX=self.DMAX, DDW=ddw)
        out, st, wr, so = A.run_tb_engine2(mem, prog, self.ext, AW=self.AW, L=self.L, DMAX=self.DMAX,
                                           exe=exe or self.exe, **kw)
        return ref, m, out, st, wr, so

    def test_random_transfers_both_directions(self):
        rng = np.random.default_rng(5)
        N = 1 << self.AW
        n_rd = n_wr = 0
        for trial in range(6):
            mem = np.zeros(N, np.uint32)
            mem[0x8000:0x10000] = rng.integers(0, 1 << 32, 0x8000, dtype=np.uint64).astype(np.uint32)
            P, d = [], 100
            for k in range(10):
                dr = int(rng.integers(0, 2))
                n = int(rng.choice([1, 2, 7, 8, 9, 15, 63, 257, 1000, 3000]))
                woff = int(rng.integers(0, 8))                  # word position inside the 32-byte beat
                ea = 4 * (8 * int(rng.integers(0, (len(self.data) - n - 16) // 8)) + woff)
                if dr == 0:
                    la = int(rng.integers(0x1000, 0x7000))
                    n_rd += 1
                else:
                    la = int(rng.integers(0x8000, 0x10000 - n))
                    ea = 0x0100_0000 + ea                       # write sink: any address
                    n_wr += 1
                mem[d:d + 4] = [dr, ea, la, n]
                P.append(A.h2_ins("DMAD", a=d))
                d += 8
            P.append(A.h2_ins("END"))
            ref, m, out, st, wr, so = self.both(mem, P, lat=(0, 100)[trial % 2], gap=(0, 30)[trial // 3])
            self.assertEqual((m["err"], st["err"]), ("done", 0), so[-1500:])
            self.assertTrue(np.array_equal(out, ref), f"trial {trial}: {np.nonzero(out != ref)[0][:10]}")
            self.assertEqual(wr, m["dma_writes"], f"trial {trial}")
        REC["random_transfers"] = dict(trials=6, reads=n_rd, writes=n_wr, bit_exact=True,
                                       lat=[0, 100], gap_percent=[0, 30])

    def test_indexed_gather_and_full_program(self):
        N = 1 << self.AW
        row_words = 896                                         # a Qwen2.5-0.5B embedding row
        for row in (0, 5, 33):
            mem = np.zeros(N, np.uint32)
            mem[100:106] = [2, 4, 2000, row_words, 120, row_words * 4]     # base + 4: not beat aligned
            mem[120] = row
            ref, m, out, st, _, so = self.both(mem, [A.h2_ins("DMAD", a=100), A.h2_ins("END")])
            self.assertEqual(st["err"], 0, so[-800:])
            self.assertTrue(np.array_equal(out, ref))
            s = 1 + row * row_words
            self.assertTrue(np.array_equal(out[2000:2000 + row_words], self.data[s:s + row_words]))
        # the full program of tests/test_rtl_a5.py (every instruction) on the DDW 256 build
        t = T.TestEngine2
        t.setUpClass()
        prog_case = T.TestEngine2("test_full_program")
        prog_case.exe = A.compile_engine2(t.AW, t.L, t.DMAX, DDW=256)

        def run_both(mem, prog, **kw):
            ref = mem.copy()
            m = A.seq2_exec(ref, prog, t.extb, L=t.L, DMAX=t.DMAX, DDW=256)
            out, st, wr, so = A.run_tb_engine2(mem, prog, t.ext, AW=t.AW, L=t.L, DMAX=t.DMAX, exe=prog_case.exe, **kw)
            return ref, m, out, st, wr, so
        prog_case.run_both = run_both
        prog_case.test_full_program()                           # asserts memory / vpu cycles / DMA writes == model
        prog_case.test_errors()                                 # same error codes as the default build
        REC["engine2_full_program_ddw256"] = dict(bit_exact=True, errors_identical=True,
                                                  status=T.REC.get("engine2_program", {}).get("status"))

    def test_throughput_vs_default(self):
        """bytes per DMA cycle for 4,096 words: the 32-bit default, DDW 256 and DDW 512 builds, AXI latency 0 and 100.
        A 256-bit beat carries 32 bytes, so DDW 256 can approach but not exceed 32 B / cycle; the A4 gate (>= 32 B /
        cycle) is checked on DDW 512 (64-byte beats), the 256-bit figure is reported as measured."""
        N = 1 << self.AW
        exes = {32: A.compile_engine2(self.AW, self.L, self.DMAX), 256: self.exe,
                512: A.compile_engine2(self.AW, self.L, self.DMAX, DDW=512)}
        res = {}
        for ddw, exe in exes.items():
            for lat in (0, 100):
                mem = np.zeros(N, np.uint32)
                mem[100:104] = [0, 0, 0x2000, 4096]
                mem[108:112] = [1, 0x200000, 0x2000, 4096]     # and write it back out
                P = [A.h2_ins("DMAD", a=100), A.h2_ins("DMAD", a=108), A.h2_ins("END")]
                ref = mem.copy()
                m = A.seq2_exec(ref, P[:1] + P[2:], self.extb, L=self.L, DMAX=self.DMAX, DDW=ddw)
                out, st, _, _ = A.run_tb_engine2(mem, P[:1] + P[2:], self.ext, AW=self.AW, L=self.L, DMAX=self.DMAX,
                                                 exe=exe, lat=lat)
                self.assertEqual(st["err"], 0)
                self.assertTrue(np.array_equal(out, ref))
                rd = st["dma_cycles"]
                out2, st2, wr2, _ = A.run_tb_engine2(mem, P, self.ext, AW=self.AW, L=self.L, DMAX=self.DMAX, exe=exe,
                                                     lat=lat)
                self.assertEqual(st2["err"], 0)
                self.assertEqual(len(wr2), 4096)
                res[f"ddw{ddw}_lat{lat}"] = dict(read_dma_cycles=rd, read_bytes_per_cycle=round(4096 * 4 / rd, 2),
                                                 write_dma_cycles=st2["dma_cycles"] - rd,
                                                 write_bytes_per_cycle=round(4096 * 4 / (st2["dma_cycles"] - rd), 2))
        self.assertGreaterEqual(res["ddw512_lat0"]["read_bytes_per_cycle"], 32.0)
        self.assertGreaterEqual(res["ddw512_lat100"]["read_bytes_per_cycle"], 32.0)
        for lat in (0, 100):                                    # wide builds strictly faster than the default
            self.assertGreater(res[f"ddw256_lat{lat}"]["read_bytes_per_cycle"],
                               4 * res[f"ddw32_lat{lat}"]["read_bytes_per_cycle"])
        REC["throughput_4096_words"] = res

if __name__ == "__main__":
    unittest.main()
