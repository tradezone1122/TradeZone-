#!/usr/bin/env python3
"""R2: AXI4-Lite -> mesh host bridge (rtl/vz_mesh_host_axil.sv) in front of the multi-engine top
(rtl/vz_multi_engine2.sv), driven ONLY through AXI4-Lite (rtl/tb/tb_multi_engine2_axil.sv), HDL simulation (Verilator).
Labels: HDL-SIM (cycles, no frequency, testbench memory models, not hardware).

  * the tensor-parallel QMV + engine-to-engine gather + SiLU script of tests/test_rtl_multi_engine.py, sent through the
    bridge: results == the single-engine device model (tools/vz_a5.py seq2_exec) bit for bit; 192 read responses with
    a 64-entry RX queue, so the driver's response credits are exercised; nothing dropped; the DONE interrupt fires;
  * contract violation detected, not silent: a 300-word COPY addressed to the host (node 0) overruns the RX queue ->
    the bridge drops and COUNTS the flits (RX_DROPPED > 0), the mesh itself never blocks (VC 0 always consumed).
"""
import json
import os
import re
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import vz_a5 as A  # noqa: E402
import vz_multi as MU  # noqa: E402
import vz_vpu as V  # noqa: E402
from test_rtl_a5 import rand_q4  # noqa: E402

HAVE = shutil.which("verilator") is not None
REC = {}
TMP = tempfile.mkdtemp(prefix="axil_")


def bridge(so):
    line = next(ln for ln in so.splitlines() if ln.startswith("BRIDGE"))
    return {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}


@unittest.skipUnless(HAVE, "verilator not installed")
class TestMeshHostAxil(unittest.TestCase):
    AW, L, DMAX = 16, 16, 256

    @classmethod
    def setUpClass(cls):
        cls.exe = MU.compile_multi(AW=cls.AW, L=cls.L, DMAX=cls.DMAX, axil=True)
        rng = np.random.default_rng(3)
        cls.M, cls.K = 96, 256
        cls.codes, cls.meta = rand_q4(rng, cls.M, cls.K)
        img = A.ExtImage()
        cls.coff, cls.moff = img.add(cls.codes), img.add(cls.meta)
        cls.ext = os.path.join(TMP, "ext.bin")
        img.write(cls.ext)
        cls.extb = A.read_bytes(cls.ext)
        cls.x = rng.standard_normal(cls.K).astype(np.float32)

    @classmethod
    def tearDownClass(cls):
        p = os.path.join(ROOT, "results", "a_items", "mesh_host_axil.json")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        REC["label"] = ("HDL-SIM (Verilator): rtl/vz_mesh_host_axil.sv + rtl/vz_multi_engine2.sv (2 x 2, 3 x engine2), "
                        "driven only through AXI4-Lite; cycles only, no frequency, not hardware")
        with open(p, "w") as f:
            json.dump(REC, f, indent=1)
        shutil.rmtree(TMP, True)

    def test_tensor_parallel_through_axil(self):
        M, K, G, rows = self.M, self.K, self.K // 64, 32
        xw = self.x.view(np.uint32)
        ref = np.zeros(1 << self.AW, np.uint32)
        ref[1000:1000 + K] = xw
        ref[100:111] = A.qmv_desc(self.coff, self.moff, M, K, 1000, 2000, blk=32)
        prog_ref = [A.h2_ins("QMVD", a=100), A.h2_ins("VPU", sub=V.VOP["SILU"], ln=M, a=2000, d=3000),
                    A.h2_ins("END")]
        self.assertEqual(A.seq2_exec(ref, prog_ref, self.extb, L=self.L, DMAX=self.DMAX)["err"], "done")
        h = MU.Host()
        for e in range(3):
            h.write(e, 1000, xw, two=True)
            h.write(e, 100, A.qmv_desc(self.coff + e * rows * G * 32, self.moff + e * rows * G * 4, rows, K, 1000,
                                       2000, blk=32))
            h.program(e, [A.h2_ins("QMVD", a=100), A.h2_ins("END")])
        for e in range(3):
            h.start(e)
        h.wait(MU.DONE, 3)
        h.copym(1, 2000, rows, [0], 2000 + rows, tag=1)
        h.copy(2, 2000, rows, 0, 2000 + 2 * rows, tag=2)
        h.wait(MU.CDONE, 2)
        h.poll_rx(0, 2 * rows)
        h.program(0, [A.h2_ins("VPU", sub=V.VOP["SILU"], ln=M, a=2000, d=3000), A.h2_ins("END")], base=8)
        h.start(0, pc=8)
        h.wait(MU.DONE, 4)
        h.read(0, 3000, M, tag=7)
        h.read(0, 2000, M, tag=8)
        h.wait(MU.RDATA, 2 * M)
        rx, _, res, eng, so = MU.run_multi(self.exe, h, self.ext)
        b = bridge(so)
        self.assertEqual(res["timeout"], 0, so[-2000:])
        self.assertEqual(res["dropped"], 0)
        self.assertEqual(b["rx_dropped"], 0)
        self.assertLessEqual(b["max_outstanding"], 64)
        self.assertGreater(b["irq_cycles"], 0)
        dones = [f for _, f in rx if f["cmd"] == MU.DONE]
        self.assertEqual(len(dones), 4)
        self.assertTrue(all(f["d0"] == 0 for f in dones))
        got = {(f["tag"], f["addr"]): f["d1"] for _, f in rx if f["cmd"] == MU.RDATA}
        y = np.array([got[(8, 2000 + i)] for i in range(M)], np.uint32)
        out = np.array([got[(7, 3000 + i)] for i in range(M)], np.uint32)
        self.assertTrue(np.array_equal(y, ref[2000:2000 + M]))
        self.assertTrue(np.array_equal(out, ref[3000:3000 + M]))
        REC["tensor_parallel_through_axil"] = dict(bit_exact_vs_single_engine=True, total_cycles=res["cycles"],
                                                   flits_received=res["received"], **b)

    def test_rx_overflow_counted(self):
        h = MU.Host()
        h.write(0, 4000, np.arange(300, dtype=np.uint32) + 1, two=True)
        h.send(0, MU.COPY, addr=4000, d0=0, d1=300, tag=3)          # to node (0, 0) = the host: violates the contract
        h.wait(MU.WRD, 64)                                          # the driver drains what the RX queue kept
        h.stat(0)
        h.wait(MU.STATR, 1)
        rx, _, res, eng, so = MU.run_multi(self.exe, h, self.ext, maxcyc=2000000)
        b = bridge(so)
        self.assertEqual(res["timeout"], 0, so[-2000:])
        self.assertGreater(b["rx_dropped"], 0)                        # detected and counted, never silent
        wrd = [f for _, f in rx if f["cmd"] == MU.WRD]
        cd = [f for _, f in rx if f["cmd"] == MU.CDONE]
        self.assertEqual(len(wrd) + len(cd) + b["rx_dropped"], 301)   # 300 data flits + COPYDONE, all accounted for
        REC["rx_overflow"] = dict(data_flits=300, received=len(wrd), copydone_received=len(cd),
                                  dropped_and_counted=b["rx_dropped"])

if __name__ == "__main__":
    unittest.main()
