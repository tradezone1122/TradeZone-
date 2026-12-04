#!/usr/bin/env python3
"""Q6: multi-engine execution — rtl/vz_multi_engine2.sv (2 x 2 virtual-channel mesh: host port + 3 engine2 instances,
each with its own AXI memory models), HDL simulation (Verilator). Labels: HDL-SIM (cycles, no frequency, testbench
memory models, not hardware).

  * tensor-parallel matrix-vector product: a Q4 [96, 256] matrix split by rows over the 3 engines (32 rows each,
    every engine streams only its slice from its own weight port), the partial results gathered engine-to-engine over
    the mesh (COPY: engine memory -> engine memory, no host copy), then SiLU on the gathered vector on engine 0; the
    96 results read back by the host == the single-engine device model (tools/vz_a5.py seq2_exec running the
    un-split QMVD + SiLU) bit for bit;
  * deadlock stress: six engine-to-engine COPY streams (600 words each), first a cyclic ring 0 -> 1 -> 2 -> 0 running
    on all three engines at the same time (each engine injecting and ejecting at once — the message-dependent
    deadlock case of a single-class network), then the reverse ring, with host status / read requests queued behind
    them — all complete; every destination word checked;
  * requests refused while an engine runs (WR, IWH, START, RD, COPY): counted, consumed, memory unchanged; the
    mesh drops nothing.
Results: results/a_items/multi_engine.json.        python3 tests/test_rtl_multi_engine.py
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
import vz_multi as MU  # noqa: E402
import vz_vpu as V  # noqa: E402
from test_rtl_a5 import rand_q4  # noqa: E402

HAVE = shutil.which("verilator") is not None
REC = {}
TMP = tempfile.mkdtemp(prefix="multi_")


@unittest.skipUnless(HAVE, "verilator not installed")
class TestMultiEngine(unittest.TestCase):
    AW, L, DMAX = 16, 16, 256

    @classmethod
    def setUpClass(cls):
        cls.exe = MU.compile_multi(AW=cls.AW, L=cls.L, DMAX=cls.DMAX)
        rng = np.random.default_rng(3)
        cls.M, cls.K = 96, 256
        cls.G = cls.K // 64
        cls.codes, cls.meta = rand_q4(rng, cls.M, cls.K)
        img = A.ExtImage()
        cls.coff, cls.moff = img.add(cls.codes), img.add(cls.meta)
        cls.ext = os.path.join(TMP, "ext.bin")
        img.write(cls.ext)
        cls.extb = A.read_bytes(cls.ext)
        cls.x = rng.standard_normal(cls.K).astype(np.float32)

    @classmethod
    def tearDownClass(cls):
        p = os.path.join(ROOT, "results", "a_items", "multi_engine.json")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        REC["label"] = ("HDL-SIM (Verilator): rtl/vz_multi_engine2.sv, 2 x 2 VC mesh, 3 x engine2, testbench AXI "
                        "memory models; cycles only, no frequency, not hardware")
        with open(p, "w") as f:
            json.dump(REC, f, indent=1)
        shutil.rmtree(TMP, True)

    def test_tensor_parallel_qmv_gather_silu(self):
        M, K, G, rows = self.M, self.K, self.G, 32
        xw = self.x.view(np.uint32)
        # reference: ONE engine, un-split QMVD over all 96 rows, then SiLU
        ref = np.zeros(1 << self.AW, np.uint32)
        ref[1000:1000 + K] = xw
        ref[100:111] = A.qmv_desc(self.coff, self.moff, M, K, 1000, 2000, blk=32)
        prog_ref = [A.h2_ins("QMVD", a=100), A.h2_ins("VPU", sub=V.VOP["SILU"], ln=M, a=2000, d=3000),
                    A.h2_ins("END")]
        m = A.seq2_exec(ref, prog_ref, self.extb, L=self.L, DMAX=self.DMAX)
        self.assertEqual(m["err"], "done")
        h = MU.Host()
        for e in range(3):                                   # every engine: its 32-row slice of the weights
            h.write(e, 1000, xw)
            h.write(e, 100, A.qmv_desc(self.coff + e * rows * G * 32, self.moff + e * rows * G * 4, rows, K, 1000,
                                       2000, blk=32))
            h.program(e, [A.h2_ins("QMVD", a=100), A.h2_ins("END")])
        for e in range(3):
            h.start(e)
        h.wait(MU.DONE, 3)
        h.copy(1, 2000, rows, 0, 2000 + rows, tag=1)          # gather y over the mesh, engine to engine
        h.copy(2, 2000, rows, 0, 2000 + 2 * rows, tag=2)
        h.wait(MU.CDONE, 2)
        h.poll_rx(0, 2 * rows)
        h.program(0, [A.h2_ins("VPU", sub=V.VOP["SILU"], ln=M, a=2000, d=3000), A.h2_ins("END")])
        h.start(0)
        h.wait(MU.DONE, 4)
        h.read(0, 3000, M, tag=7)
        h.read(0, 2000, M, tag=8)
        h.wait(MU.RDATA, 2 * M)
        rx, _, res, eng, so = MU.run_multi(self.exe, h, self.ext)
        self.assertEqual(res["timeout"], 0, so[-2000:])
        self.assertEqual(res["dropped"], 0)
        dones = [f for _, f in rx if f["cmd"] == MU.DONE]
        self.assertEqual(len(dones), 4)
        self.assertTrue(all(f["d0"] == 0 for f in dones), dones)
        got = {(f["tag"], f["addr"]): f["d1"] for _, f in rx if f["cmd"] == MU.RDATA}
        y = np.array([got[(8, 2000 + i)] for i in range(M)], np.uint32)
        out = np.array([got[(7, 3000 + i)] for i in range(M)], np.uint32)
        self.assertTrue(np.array_equal(y, ref[2000:2000 + M]), "gathered QMV result != single-engine model")
        self.assertTrue(np.array_equal(out, ref[3000:3000 + M]), "SiLU result != single-engine model")
        cyc = {f"engine{(f['sx'] + 2 * f['sy']) - 1}": f["d1"] for _, f in rx if f["cmd"] == MU.DONE}
        t_done3 = sorted(c for c, f in rx if f["cmd"] == MU.DONE)[2]
        t_cd = max(c for c, f in rx if f["cmd"] == MU.CDONE)
        REC["tensor_parallel"] = dict(M=M, K=K, engines=3, rows_per_engine=rows, bit_exact_vs_single_engine=True,
                                      total_cycles=res["cycles"], engine_cycles_last_run=cyc,
                                      cycle_all_three_qmv_done=t_done3, cycle_gather_done=t_cd,
                                      flits_received_by_host=res["received"])

    def test_concurrent_copies_deadlock_stress(self):
        n = 600
        rng = np.random.default_rng(9)
        data = {e: rng.integers(0, 1 << 32, n, dtype=np.uint64).astype(np.uint32) for e in range(3)}
        h = MU.Host()
        for e in range(3):
            h.write(e, 4000, data[e])
        # first a CYCLIC set running at the same time on all three engines (0 -> 1 -> 2 -> 0: every engine sends and
        # receives at once, the pattern that deadlocks a single-class network), then the reverse ring queued behind it
        pairs = [(0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)]
        dst = {}
        for k, (a, b) in enumerate(pairs):
            dst[(a, b)] = 10000 + 1000 * a
            h.copy(a, 4000, n, b, dst[(a, b)], tag=k)
        for k, (a, b) in enumerate(pairs):                    # status / read requests queued behind the copies
            h.stat(b)
            h.read(a, 4000, 3, tag=100 + k)
        h.wait(MU.CDONE, len(pairs))
        for e in range(3):
            h.poll_rx(e, 2 * n)
        for (a, b), d in dst.items():
            h.read(b, d, n, tag=200 + 10 * a + b)
        h.wait(MU.RDATA, len(pairs) * (n + 3))
        rx, _, res, eng, so = MU.run_multi(self.exe, h, self.ext)
        self.assertEqual(res["timeout"], 0, so[-2000:])
        self.assertEqual(res["dropped"], 0)
        cd = [f for _, f in rx if f["cmd"] == MU.CDONE]
        self.assertEqual(len(cd), 6)
        self.assertTrue(all(f["d0"] == 0 for f in cd))
        got = {(f["tag"], f["addr"]): f["d1"] for _, f in rx if f["cmd"] == MU.RDATA}
        for (a, b), d in dst.items():
            w = np.array([got[(200 + 10 * a + b, d + i)] for i in range(n)], np.uint32)
            self.assertTrue(np.array_equal(w, data[a]), f"copy {a}->{b}")
        self.assertTrue(all(e["refused"] == 0 for e in eng))
        t_first3 = sorted(c for c, f in rx if f["cmd"] == MU.CDONE)[:3]
        REC["deadlock_stress"] = dict(streams=pairs, first_ring_copydone_cycles=t_first3, words_per_stream=n,
                                      all_completed=True, data_checked=True,
                                      total_cycles=res["cycles"], host_flits_received=res["received"],
                                      last_copydone_cycle=max(c for c, f in rx if f["cmd"] == MU.CDONE))

    def test_requests_refused_while_running(self):
        h = MU.Host()
        h.write(0, 500, np.full(8, 0x3F800000, np.uint32))
        prog = [A.h2_ins("VPU", sub=V.VOP["SILU"], ln=4000, a=8000, d=20000) for _ in range(6)] + [A.h2_ins("END")]
        h.program(0, prog)
        h.start(0)
        h.send(0, MU.WR, addr=500, d1=0xDEADBEEF)              # all refused: engine 0 is running
        h.send(0, MU.IWL, d0=0, d1=0)
        h.send(0, MU.IWH, addr=0, d0=0, d1=0)
        h.start(0)
        h.read(0, 500, 1, tag=5)
        h.copy(0, 500, 8, 1, 600, tag=6)
        h.wait(MU.DONE, 1)
        h.read(0, 500, 8, tag=9)                              # unchanged after the run
        h.wait(MU.RDATA, 9)
        h.stat(0)
        h.wait(MU.STATR, 1)
        rx, _, res, eng, so = MU.run_multi(self.exe, h, self.ext)
        self.assertEqual(res["timeout"], 0, so[-2000:])
        r5 = [f for _, f in rx if f["cmd"] == MU.RDATA and f["tag"] == 5]
        self.assertEqual(r5[0]["d0"], 1)                       # refused read flagged
        cd = [f for _, f in rx if f["cmd"] == MU.CDONE]
        self.assertEqual(cd[0]["d0"], 1)                       # refused copy flagged
        r9 = [f["d1"] for _, f in rx if f["cmd"] == MU.RDATA and f["tag"] == 9]
        self.assertEqual(r9, [0x3F800000] * 8)
        self.assertEqual(eng[0]["refused"], 5)                 # WR, IWH, START, RD, COPY
        dn = [f for _, f in rx if f["cmd"] == MU.DONE]
        self.assertEqual(len(dn), 1)
        self.assertEqual(dn[0]["d0"], 0)
        REC["refusals"] = dict(refused=eng[0]["refused"], rd_flag=1, copy_flag=1, memory_unchanged=True,
                               dropped=res["dropped"])


if __name__ == "__main__":
    unittest.main()
