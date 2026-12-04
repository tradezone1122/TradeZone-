#!/usr/bin/env python3
"""Q4 (FPGA preparation): the engine2 board wrapper rtl/vz_engine2_axi.sv, driven ONLY through its AXI4-Lite port by
rtl/tb/tb_engine2_axi.sv (data memory and program loaded over AXI-Lite, START, STATUS polled, interrupt, results read
back over AXI-Lite), with the weight / DMA AXI4 masters at 64-bit board addresses (bases 0x8_0000_0000 /
0xC_0000_0000). Label: HDL-SIM (Verilator). No FPGA was used; this is the RTL that a board top would instantiate.

Checks (each against tools/vz_a5.py seq2_exec, the bit-exact device model):
  * the every-instruction program of tests/test_rtl_a5.py on the default build and on the all-options build
    (QWDW 512, QMW 8, QOUTS 8, MFS, VFP, DDW 256): memory, VPU cycles and DMA writes == model; interrupt raised;
    no AXI address outside the configured base window;
  * a host data write while the engine runs is refused (SLVERR, STATUS[15]) and never reaches the memory;
  * error programs: the same codes as the bare engine (illegal op 9, QMV 13, DMA 14) through STATUS.
Results: results/a_items/fpga_board_engine2.json.        python3 tests/test_fpga_board_engine2.py
"""
import json
import os
import shutil
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import vz_a5 as A  # noqa: E402
import vz_vpu as V  # noqa: E402
import test_rtl_a5 as T  # noqa: E402

HAVE = shutil.which("verilator") is not None
REC = {}
RES = os.path.join(ROOT, "results", "a_items", "fpga_board_engine2.json")
FAST = dict(QWDW=512, QMW=8, QOUTS=8, MFS=1, VFP=1, DDW=256)


@unittest.skipUnless(HAVE, "verilator not installed")
class TestBoardWrapper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        T.TestEngine2.setUpClass()                     # the image / matrices of the engine2 tests
        cls.t = T.TestEngine2
        cls.exes = {}

    @classmethod
    def tearDownClass(cls):
        os.makedirs(os.path.dirname(RES), exist_ok=True)
        REC["label"] = "HDL-SIM (Verilator) of rtl/vz_engine2_axi.sv driven over AXI4-Lite; not an FPGA run"
        with open(RES, "w") as f:
            json.dump(REC, f, indent=1)

    def exe(self, name, **kw):
        if name not in self.exes:
            t = self.t
            self.exes[name] = A.compile_engine2(t.AW, t.L, t.DMAX, board=True, **kw)
        return self.exes[name]

    def case(self, name, **kw):
        """a TestEngine2 instance whose run_both goes through the board wrapper build `name`"""
        t = self.t
        c = T.TestEngine2("test_full_program")
        exe = self.exe(name, **kw)
        ddw = kw.get("DDW", 32)
        q = dict(QWDW=kw.get("QWDW", 256), MFS=kw.get("MFS", 0), VFP=kw.get("VFP", 0), DDW=ddw)
        stats = []

        def run_both(mem, prog, **k):
            k.pop("hwe_at", None)
            ref = mem.copy()
            m = A.seq2_exec(ref, prog, t.extb, L=t.L, DMAX=t.DMAX, **q)
            out, st, wr, so = A.run_tb_engine2(mem, prog, t.ext, AW=t.AW, L=t.L, DMAX=t.DMAX, exe=exe, **k)
            self.assertEqual(st.get("bad_base"), 0, so[-500:])
            stats.append(st)
            return ref, m, out, st, wr, so
        c.run_both = run_both
        return c, stats

    def test_full_program_default_and_fast(self):
        for name, kw in (("default", {}), ("all_options", FAST)):
            c, stats = self.case(name, **kw)
            c.test_full_program()                      # memory / vpu cycles / DMA writes == model (asserts inside)
            st = stats[-1]
            self.assertEqual(st["irq"], 1)
            REC[f"full_program_{name}"] = dict(build=kw or "default", bit_exact=True, irq=st["irq"],
                                               cycles=st["cycles"], qmv_cycles=st["qmv_cycles"],
                                               dma_cycles=st["dma_cycles"], vpu_cycles=st["vpu_cycles"])

    def test_errors_through_status(self):
        c, stats = self.case("default")
        t = self.t
        N = 1 << t.AW
        base = np.zeros(N, np.uint32)
        cases = [("illegal op", [(10 << 120), A.h2_ins("END")], base, (9, 0, 0))]
        m2 = base.copy()
        m2[200:211] = A.qmv_desc(t.wq_off[0], t.wq_off[1], 64, 100, 10, 500)
        cases.append(("QMVD bad K", [A.h2_ins("QMVD", a=200), A.h2_ins("END")], m2, (13, 1, 0)))
        m5 = base.copy()
        m5[240:244] = [0, len(t.extb) - 8, 4000, 8]
        cases.append(("DMAD DECERR", [A.h2_ins("DMAD", a=240), A.h2_ins("END")], m5, (14, 0, 4)))
        res = {}
        for name, prog, mm, want in cases:
            _, m, out, st, _, so = c.run_both(mm, prog, nload=4096, ndump=16)
            self.assertEqual((st["err"], st["qmv_err"], st["dma_err"]), want, name)
            self.assertEqual((m["err"], m["qmv_err"], m["dma_err"]), want, name + " (model)")
            self.assertEqual(st["irq"], 1, name)
            res[name] = dict(err=st["err"], qmv_err=st["qmv_err"], dma_err=st["dma_err"])
        REC["errors"] = res

    def test_host_write_while_busy_refused(self):
        c, stats = self.case("default")
        t = self.t
        N = 1 << t.AW
        mem = np.zeros(N, np.uint32)
        mem[0:200] = T.f32w(np.arange(200) * 0.5)
        P = [A.h2_ins("VPU", sub=V.VOP["ADD"], ln=200, a=0, b=0, d=1000)] * 8 + [A.h2_ins("END")]
        ref, m, out, st, _, so = c.run_both(mem, P, extra=["+BUSYW=1"])
        self.assertEqual(st["err"], 0)
        self.assertEqual(st["busy_write_refused"], 1)
        self.assertEqual(st["werr"], 1)
        self.assertEqual(st["start_pc_busy_refused"], 1)  # R2: a START_PC write while running is refused as well
        self.assertEqual(st["start_pc_after"], 0)          # ... and does not change START_PC
        self.assertTrue(np.array_equal(out, ref))      # word 0 not overwritten by the refused write
        REC["busy_write_refused"] = dict(slverr=1, memory_unchanged=True, start_pc_write_refused=1,
                                         start_pc_unchanged=True)

    def test_resident_program_start_pc(self):
        """R2 (register map v3): START_PC selects the first instruction. The program is loaded at instruction 300 and
        instructions 0..299 hold an illegal opcode, so a wrapper that ignored START_PC would stop with err 9."""
        c, stats = self.case("default")
        t = self.t
        N = 1 << t.AW
        mem = np.zeros(N, np.uint32)
        mem[0:200] = T.f32w(np.arange(200) * 0.25)
        P = [A.h2_ins("VPU", sub=V.VOP["ADD"], ln=200, a=0, b=0, d=1000),
             A.h2_ins("VPU", sub=V.VOP["SILU"], ln=200, a=1000, d=2000), A.h2_ins("END")]
        ref, m, out, st, _, so = c.run_both(mem, P, extra=["+PBASE=300"])
        self.assertEqual(m["err"], "done")
        self.assertEqual(st["err"], 0, so[-500:])
        self.assertEqual(st["start_pc"], 300)
        self.assertEqual(st["pc"], 300 + len(P) - 1)    # stopped on the END of the resident program
        self.assertTrue(np.array_equal(out, ref))
        REC["resident_program_start_pc"] = dict(start_pc=300, final_pc=st["pc"], bit_exact=True, irq=st["irq"])


if __name__ == "__main__":
    unittest.main()
