#!/usr/bin/env python3
"""R2: multi-engine data movement and resident programs — rtl/vz_multi_engine2.sv with the R2 node agent
(rtl/vz_engine2_node.sv), HDL simulation (Verilator). Labels: HDL-SIM (cycles of this configuration and testbench
memory models, no frequency, not hardware).

  * pipelined COPY (one memory read and one flit per cycle) and two-word data flits (WRD2, DDW >= 64): every word
    checked, odd lengths (single-word tail), both WN = 1 (DDW 32) and WN = 2 (DDW 64);
  * COPYM multicast: engine 0 -> {engine 1, engine 2} with each word read once; every destination word checked;
  * WR2 host writes (two words per flit) at WN = 1 and WN = 2, including a WRD stream arriving in the same cycles;
  * resident programs: two programs loaded at different instruction addresses, either started by START's pc field,
    results == the single-engine device model (tools/vz_a5.py seq2_exec) bit for bit;
  * measured cycles per word for COPY / COPYM (results/a_items/multi_engine_r2.json).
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

HAVE = shutil.which("verilator") is not None
REC = {}
TMP = tempfile.mkdtemp(prefix="multi_r2_")


@unittest.skipUnless(HAVE, "verilator not installed")
class TestMultiEngineR2(unittest.TestCase):
    AW, L, DMAX = 16, 16, 256

    @classmethod
    def setUpClass(cls):
        cls.exe = {32: MU.compile_multi(AW=cls.AW, L=cls.L, DMAX=cls.DMAX, DDW=32),
                   64: MU.compile_multi(AW=cls.AW, L=cls.L, DMAX=cls.DMAX, DDW=64)}
        cls.ext = os.path.join(TMP, "ext.bin")                # no weights needed: an all-zero external image
        with open(cls.ext, "wb") as f:
            f.write(bytes(4096))

    @classmethod
    def tearDownClass(cls):
        p = os.path.join(ROOT, "results", "a_items", "multi_engine_r2.json")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        REC["label"] = ("HDL-SIM (Verilator): rtl/vz_multi_engine2.sv (R2 node agent), 2 x 2 VC mesh, 3 x engine2, "
                        "testbench AXI memory models; cycles only, no frequency, not hardware")
        with open(p, "w") as f:
            json.dump(REC, f, indent=1)
        shutil.rmtree(TMP, True)

    def _run(self, ddw, h):
        rx, _, res, eng, so = MU.run_multi(self.exe[ddw], h, self.ext)
        self.assertEqual(res["timeout"], 0, so[-2000:])
        self.assertEqual(res["dropped"], 0)
        return rx, res, eng

    def _copy_case(self, ddw):
        n = 1001                                               # odd: the last chunk is one word
        rng = np.random.default_rng(ddw)
        data = rng.integers(0, 1 << 32, n, dtype=np.uint64).astype(np.uint32)
        h = MU.Host()
        h.write(0, 4000, data, two=True)
        h.write(0, 9000, [7], two=True)                        # single word through the WR2 path's tail
        h.stat(0)
        h.wait(MU.STATR, 1)
        h.copy(0, 4000, n, 1, 20000, tag=1)                    # unicast COPY
        h.wait(MU.CDONE, 1)
        h.copym(0, 4000, n, [1, 2], 30000, tag=2)              # multicast COPYM
        h.wait(MU.CDONE, 2)
        h.poll_rx(1, 2 * n)
        h.poll_rx(2, n)
        h.read(1, 20000, n, tag=10)
        h.read(1, 30000, n, tag=11)
        h.read(2, 30000, n, tag=12)
        h.read(0, 9000, 1, tag=13)
        h.wait(MU.RDATA, 3 * n + 1)
        rx, res, eng = self._run(ddw, h)
        got = {(f["tag"], f["addr"]): f["d1"] for _, f in rx if f["cmd"] == MU.RDATA}
        for tag, base in ((10, 20000), (11, 30000), (12, 30000)):
            w = np.array([got[(tag, base + i)] for i in range(n)], np.uint32)
            self.assertTrue(np.array_equal(w, data), f"DDW {ddw} tag {tag}")
        self.assertEqual(got[(13, 9000)], 7)
        cds = {f["tag"]: (c, f) for c, f in rx if f["cmd"] == MU.CDONE}
        self.assertTrue(all(f["d0"] == 0 for _, f in cds.values()))
        self.assertTrue(all(e["refused"] == 0 for e in eng))
        t_stat = next(c for c, f in rx if f["cmd"] == MU.STATR)
        c1 = cds[1][0] - t_stat
        c2 = cds[2][0] - cds[1][0]
        REC[f"copy_ddw{ddw}"] = dict(words=n, words_per_flit=2 if ddw >= 64 else 1,
                                     unicast_cycles_incl_request=c1, unicast_cycles_per_word=round(c1 / n, 3),
                                     multicast_2_dest_cycles_incl_request=c2,
                                     multicast_cycles_per_word_per_dest=round(c2 / (2 * n), 3),
                                     data_checked=True)
        return c1, c2

    def test_copy_and_multicast_wn1(self):
        c1, c2 = self._copy_case(32)
        self.assertLess(c1, 1.3 * 1001)                        # one flit per word, pipelined (Q6: 3 cycles / word)

    def test_copy_and_multicast_wn2(self):
        c1, c2 = self._copy_case(64)
        self.assertLess(c1, 0.7 * 1001)                        # two words per flit

    def test_wr2_against_wrd_stream(self):
        """WR2 requests to engine 1 while engine 0 streams WRD / WRD2 into engine 1: no word lost"""
        for ddw in (32, 64):
            n = 300
            rng = np.random.default_rng(5 + ddw)
            a = rng.integers(0, 1 << 32, n, dtype=np.uint64).astype(np.uint32)
            b = rng.integers(0, 1 << 32, 2 * n, dtype=np.uint64).astype(np.uint32)
            h = MU.Host()
            h.write(0, 1000, a, two=True)
            h.copy(0, 1000, n, 1, 5000, tag=1)
            h.write(1, 8000, b, two=True)                      # interleaves with the WRD stream at engine 1
            h.wait(MU.CDONE, 1)
            h.poll_rx(1, n)
            h.read(1, 5000, n, tag=2)
            h.read(1, 8000, 2 * n, tag=3)
            h.wait(MU.RDATA, 3 * n)
            rx, res, eng = self._run(ddw, h)
            got = {(f["tag"], f["addr"]): f["d1"] for _, f in rx if f["cmd"] == MU.RDATA}
            self.assertTrue(np.array_equal(np.array([got[(2, 5000 + i)] for i in range(n)], np.uint32), a))
            self.assertTrue(np.array_equal(np.array([got[(3, 8000 + i)] for i in range(2 * n)], np.uint32), b))
            self.assertTrue(all(e["refused"] == 0 for e in eng))
        REC["wr2_against_wrd_stream"] = dict(ddw=[32, 64], data_checked=True)

    def test_resident_programs(self):
        """two programs resident at instruction 0 and 40; started by START pc; == device model"""
        rng = np.random.default_rng(11)
        x = rng.standard_normal(64).astype(np.float32).view(np.uint32)
        p0 = [A.h2_ins("VPU", sub=V.VOP["SILU"], ln=64, a=100, d=300), A.h2_ins("END")]
        p1 = [A.h2_ins("VPU", sub=V.VOP["MUL"], ln=64, a=100, b=100, d=500), A.h2_ins("END")]
        ref = np.zeros(1 << self.AW, np.uint32)
        ref[100:164] = x
        extb = A.read_bytes(self.ext)
        r1 = ref.copy()                                        # device model: program 1, then program 0
        self.assertEqual(A.seq2_exec(r1, p1, extb, L=self.L, DMAX=self.DMAX)["err"], "done")
        self.assertEqual(A.seq2_exec(r1, p0, extb, L=self.L, DMAX=self.DMAX)["err"], "done")
        h = MU.Host()
        h.write(0, 100, x)
        h.program(0, p0, base=0)
        h.program(0, p1, base=40)
        h.start(0, pc=40)
        h.wait(MU.DONE, 1)
        h.start(0, pc=0)
        h.wait(MU.DONE, 2)
        h.read(0, 300, 64, tag=1)
        h.read(0, 500, 64, tag=2)
        h.wait(MU.RDATA, 128)
        rx, res, eng = self._run(32, h)
        dn = [f for _, f in rx if f["cmd"] == MU.DONE]
        self.assertEqual(len(dn), 2)
        self.assertTrue(all(f["d0"] == 0 for f in dn))
        got = {(f["tag"], f["addr"]): f["d1"] for _, f in rx if f["cmd"] == MU.RDATA}
        self.assertTrue(np.array_equal(np.array([got[(1, 300 + i)] for i in range(64)], np.uint32), r1[300:364]))
        self.assertTrue(np.array_equal(np.array([got[(2, 500 + i)] for i in range(64)], np.uint32), r1[500:564]))
        REC["resident_programs"] = dict(programs=2, start_pcs=[40, 0], bit_exact_vs_device_model=True)


if __name__ == "__main__":
    unittest.main()
