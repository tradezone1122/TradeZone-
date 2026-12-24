#!/usr/bin/env python3
"""VZP-1 engine (hardware/void_zero_processor): the reduced VOID engine rtl/vz_engine2.sv with the VZP-1 parameters
(VPU L 2, AW 8, DMAX 16, program memory 2**6 instructions; QMV LANES 2, BANK_AW 6; XU 0: attention / MoE / top-k
units not built, their ops halt with error 9), built twice:
  REF  flip-flop memories (QMEM 0, IMEM 0, the original memory code) and
  VZP  SRAM macros (QMEM 1: QMV tile memories; IMEM 1: program memory 64 x 128 = 2 x RM_IHPSG13_1P_64x64 macros),
both run against the bit-exact device model tools/vz_a5.py seq2_exec (with the reduced QMV limits).
Checked: data memory after the run == model == other build, bit for bit; error codes equal; QMV beats and QMV cycles
identical; total cycles VZP == REF + one cycle per executed instruction (the macro read latency in state FW, documented
in rtl/vz_engine2.sv); a program that fills the whole program memory (END at the last address); a QMV pass larger than
the reduced weight bank (error from the model's limits); a host write while running (error 12).
HDL-SIM (Verilator) with the project's behavioural SRAM models (junk output on every non-read cycle). No timing."""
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
import vz_vpu as V  # noqa: E402
from test_rtl_a5 import rand_q4  # noqa: E402

HAVE = bool(shutil.which("verilator"))
TMP = tempfile.mkdtemp(prefix="vzp1e_")
OUT = os.path.join(ROOT, "hardware", "void_zero_processor", "results", "vzp1_engine_equivalence.json")
CFG = dict(AW=8, L=2, DMAX=16, IAW=6, QLANES=2, QBANK_AW=6, XU=0)
QLIM = dict(LANES=2, BANK_AW=6)
REC = {}


@unittest.skipUnless(HAVE, "verilator not installed")
class TestVzp1Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c = dict(CFG)
        AW, L, DMAX = c.pop("AW"), c.pop("L"), c.pop("DMAX")
        cls.exe = {"REF": A.compile_engine2(AW, L, DMAX, **c),
                   "VZP": A.compile_engine2(AW, L, DMAX, QMEM=1, IMEM=1, **c)}
        rng = np.random.default_rng(7)
        img = A.ExtImage()
        cls.M, cls.K = 48, 128
        cls.codes, cls.meta = rand_q4(rng, cls.M, cls.K)
        cls.big = rand_q4(rng, 160, cls.K)
        cls.coff, cls.moff = img.add(cls.codes), img.add(cls.meta)
        cls.bcoff, cls.bmoff = img.add(cls.big[0]), img.add(cls.big[1])
        cls.ext = os.path.join(TMP, "ext.bin")
        img.write(cls.ext)
        cls.extb = A.read_bytes(cls.ext)
        cls.x = rng.standard_normal(cls.K).astype(np.float32).view(np.uint32)

    def run3(self, mem, prog, **kw):
        """model, REF build, VZP build"""
        ref = mem.copy()
        m = A.seq2_exec(ref, prog, self.extb, L=CFG["L"], DMAX=CFG["DMAX"], QLIM=QLIM, XU=0)
        res = {}
        for k in ("REF", "VZP"):
            out, st, _, _ = A.run_tb_engine2(mem.copy(), prog, self.ext, AW=CFG["AW"], L=CFG["L"], DMAX=CFG["DMAX"],
                                             exe=self.exe[k], **kw)
            res[k] = (out, st)
        return ref, m, res

    def check_equal(self, name, ref, m, res, expect_err=0):
        (o0, s0), (o1, s1) = res["REF"], res["VZP"]
        self.assertEqual(s0["err"], expect_err, s0)
        self.assertEqual(s1["err"], s0["err"])
        self.assertTrue(np.array_equal(o0, ref), f"{name}: REF != model")
        self.assertTrue(np.array_equal(o1, o0), f"{name}: VZP != REF")
        for k in ("exec", "qmv_cycles", "qmv_beats"):
            if k in s0:
                self.assertEqual(s1[k], s0[k], k)
        self.assertEqual(s1["cycles"], s0["cycles"] + s0["exec"], (s0, s1))
        REC[name] = dict(err=s0["err"], model_err=m["err"], exec=s0["exec"], cycles_ref=s0["cycles"],
                         cycles_vzp=s1["cycles"], qmv_cycles=s0.get("qmv_cycles"), qmv_beats=s0.get("qmv_beats"),
                         bit_exact=True)

    def base_mem(self):
        mem = np.zeros(1 << CFG["AW"], np.uint32)
        mem[128:128 + self.K] = self.x
        return mem

    def test_qmv_silu(self):
        """QMVD (Q4G64, 48 x 128, passes of 16 rows: 8 rows x 2 groups per lane bank) then VPU SILU."""
        mem = self.base_mem()
        mem[2:13] = A.qmv_desc(self.coff, self.moff, self.M, self.K, 128, 16, blk=16)
        P = [A.h2_ins("QMVD", a=2), A.h2_ins("VPU", sub=V.VOP["SILU"], ln=self.M, a=16, d=64), A.h2_ins("END")]
        ref, m, res = self.run3(mem, P)
        self.assertEqual(m["err"], "done")
        self.check_equal("qmv_silu", ref, m, res)

    def test_full_program_memory(self):
        """63 VPU ADDs then END at the last program address (63): exercises every program-memory word."""
        mem = self.base_mem()
        mem[16:24] = np.arange(8, dtype=np.float32).view(np.uint32)
        P = [A.h2_ins("VPU", sub=V.VOP["ADD"], ln=8, a=16, b=16 + 8 * (i % 2), d=16 + 8 * ((i + 1) % 2))
             for i in range(63)] + [A.h2_ins("END")]
        self.assertEqual(len(P), 1 << CFG["IAW"])
        ref, m, res = self.run3(mem, P)
        self.assertEqual(m["err"], "done")
        self.check_equal("full_program_memory", ref, m, res)
        self.assertEqual(res["VZP"][1]["exec"], 64)

    def test_qmv_pass_exceeds_reduced_bank(self):
        """160 rows in ONE pass: 80 rows x 2 groups = 160 words per lane > 64 (BANK_AW 6): the QMV unit refuses the
        descriptor and the engine halts with error 13; the model with the reduced limits gives the same error."""
        mem = self.base_mem()
        mem[2:13] = A.qmv_desc(self.bcoff, self.bmoff, 160, self.K, 128, 16, blk=160)
        P = [A.h2_ins("QMVD", a=2), A.h2_ins("END")]
        ref, m, res = self.run3(mem, P)
        self.assertNotEqual(m["err"], "done")
        self.check_equal("qmv_pass_exceeds_bank", ref, m, res, expect_err=13)
        self.assertEqual(res["REF"][1]["qmv_err"], res["VZP"][1]["qmv_err"])

    def test_vpud_mv(self):
        """VPUD (op 9) with the fused MV command (16): d[j] = DOT(a[0:8], b + 8 j) * S for 4 rows. MV is the VPU state in
        which bank port 0 reads and port 1 writes in the same cycle (why the VPU banks stay in flip-flops in VZP-1)."""
        mem = self.base_mem()
        rng = np.random.default_rng(5)
        mem[16:24] = rng.standard_normal(8).astype(np.float32).view(np.uint32)
        mem[32:64] = rng.standard_normal(32).astype(np.float32).view(np.uint32)
        mem[80] = np.float32(0.5).view(np.uint32)
        mem[96:104] = [16, 8, 16, 32, 70, 80, 4, 8]       # op MV, len, a, b, d, s, rows, stride
        P = [A.h2_ins("VPUD", a=96), A.h2_ins("END")]
        ref, m, res = self.run3(mem, P)
        self.assertEqual(m["err"], "done")
        self.check_equal("vpud_mv", ref, m, res)
        self.assertTrue(np.any(res["VZP"][0][70:74] != 0))

    def test_removed_units_error9(self):
        """XU = 0: ATT (2), ROUTE (3), COMB (4), ATTD (6), TOPKD (10) halt with error 9 at their pc; model agrees."""
        for op in ("ATT", "ROUTE", "COMB", "ATTD", "TOPKD"):
            mem = self.base_mem()
            P = [A.h2_ins("VPU", sub=V.VOP["ADD"], ln=8, a=16, b=16, d=24), A.h2_ins(op, sub=1, ln=8, a=2), A.h2_ins("END")]
            ref, m, res = self.run3(mem, P)
            self.assertEqual(m["err"], 9, op)
            self.check_equal("removed_" + op, ref, m, res, expect_err=9)
            self.assertEqual(res["VZP"][1]["pc"], 1, op)

    def test_host_write_while_running(self):
        """a host data write while the engine runs: error 12 in both builds (the program memory is never written)."""
        mem = self.base_mem()
        mem[2:13] = A.qmv_desc(self.coff, self.moff, self.M, self.K, 128, 16, blk=16)
        P = [A.h2_ins("QMVD", a=2), A.h2_ins("END")]
        st = {}
        for k in ("REF", "VZP"):
            _, s, _, _ = A.run_tb_engine2(mem.copy(), P, self.ext, AW=CFG["AW"], L=CFG["L"], DMAX=CFG["DMAX"],
                                          exe=self.exe[k], hwe_at=40)
            st[k] = s
        self.assertEqual(st["REF"]["err"], 12)
        self.assertEqual(st["VZP"]["err"], 12)
        REC["host_write_while_running"] = dict(err_ref=st["REF"]["err"], err_vzp=st["VZP"]["err"])


@unittest.skipUnless(shutil.which("yosys"), "yosys not installed")
class TestVzp1EngineFormal(unittest.TestCase):
    def test_sequencer_properties_all_vzp1_options(self):
        """rtl/vz_engine2.sv FORMAL properties (unchanged) re-proven by temporal induction for IMEM 0/1 x XU 0/1
        (hardware/void_zero_processor/formal/fv_vzp1_engine2.sh)"""
        import subprocess
        sh = os.path.join(ROOT, "hardware", "void_zero_processor", "formal", "fv_vzp1_engine2.sh")
        p = subprocess.run(["bash", sh], capture_output=True, text=True, timeout=1800)
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("IMEM=")]
        self.assertEqual(len(lines), 4, p.stdout + p.stderr)
        self.assertTrue(all(ln.endswith("PROVEN") for ln in lines), p.stdout)
        self.assertEqual(p.returncode, 0)
        REC["formal_sequencer"] = dict(label="FORMAL (Yosys SAT temporal induction, 20 steps)", results=lines)


def tearDownModule():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(dict(label="HDL-SIM (Verilator) rtl/vz_engine2.sv VZP-1 configuration, flip-flop (REF) vs SRAM macro "
                             "(VZP: QMEM 1, IMEM 1) builds vs tools/vz_a5.py seq2_exec; tests/test_hw_vzp1_engine.py",
                       config=CFG, qmv_limits=QLIM, results=REC), f, indent=1)
    shutil.rmtree(TMP, True)


if __name__ == "__main__":
    unittest.main()
