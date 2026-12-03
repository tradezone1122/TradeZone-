#!/usr/bin/env python3
"""A-item: multiple-outstanding-read DMA (rtl/vz_dma_mo.sv) vs rtl/vz_dma.sv. HDL-SIM (Icarus), cycles only — no
hardware timing. (1) the H7 testbench rtl/tb/tb_dma.sv (random handshakes, SLVERR/DECERR windows, protocol checks)
on vz_dma_mo against the same model as vz_dma; (2) read throughput under memory latency (rtl/tb/tb_dma_lat.sv +
rtl/tb/axi_mem_file.sv +LAT).        python3 tests/test_rtl_dma_mo.py
"""
import json
import os
import shutil
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_vpu as V  # noqa: E402

REC = {}


@unittest.skipUnless(shutil.which("iverilog") and shutil.which("vvp"), "BLOCKED: Icarus Verilog not installed")
class TestDmaMo(unittest.TestCase):
    def test_h7_suite_on_mo(self):
        r = np.random.default_rng(1)
        E = r.integers(0, 2 ** 32, 1 << 16, dtype=np.uint64).astype(np.uint32)
        L = r.integers(0, 2 ** 32, 1 << 12, dtype=np.uint64).astype(np.uint32)
        descs = [(0, 0x1000 - 20, 0, 100), (0, 0x3FFC, 200, 1), (0, 0x5000, 300, 700), (1, 0x9000 - 8, 0, 333),
                 (1, 0x20000 + 4, 1000, 16), (1, 0x20044, 1100, 17), (0, 0x2, 0, 4), (0, 0, 0, 0), (0, 0, 4090, 10),
                 (0, 0xFFFFFFF0, 0, 8), (0, 0x30000, 2000, 64), (1, 0x30070, 0, 40), (1, 0x30100, 0, 64),
                 (0, 0x38000 - 64, 2100, 40)]
        err, dec = (0x30080, 0x30090), (0x38000, 0x38004)
        for seed in (7, 11, 23):
            em, lm = E.copy(), L.copy()
            want = V.dma_model(em, lm, descs, err, dec)
            ge, gl, res, viol, _ = V.run_tb_dma(E, L, descs, err, dec, seed=seed, mo=True)
            self.assertEqual(viol, 0)
            self.assertEqual([x[:2] for x in res], [w[:2] for w in want])          # err and moved identical
            for x, w in zip(res, want):                                           # issued bursts: >= , < +OUTS
                self.assertTrue(w[2] <= x[2] < w[2] + 4 if w[0] in (3, 4) else x[2] == w[2], (x, w))
            self.assertTrue(np.array_equal(ge, em))
            self.assertTrue(np.array_equal(gl, lm))
            REC.setdefault("h7_suite_on_vz_dma_mo", {})[f"seed{seed}"] = dict(
                status="PASS", protocol_violations=viol, results=[list(x) for x in res])

    def test_latency(self):
        r = np.random.default_rng(3)
        img = r.integers(0, 256, 40000, dtype=np.uint8)
        descs = [(0, 0, 1024), (0x1000 - 20, 1100, 300), (40000 - 64, 3000, 32)]   # last: DECERR past the file end
        tab = []
        for lat in (0, 8, 32, 100):
            for gap in (0, 30):
                l0, r0 = V.run_tb_dma_lat(img, descs, lat, mo=False, gap=gap)
                l1, r1 = V.run_tb_dma_lat(img, descs, lat, mo=True, gap=gap)
                self.assertTrue(np.array_equal(l0, l1))
                self.assertEqual([x[:3] for x in r0], [x[:3] for x in r1])
                self.assertEqual(r0[0][:3], (0, 1024, 64))
                self.assertEqual(r0[2][0], 4)
                ref = np.frombuffer(img[:4096].tobytes(), np.uint32)
                self.assertTrue(np.array_equal(l1[:1024], ref))
                self.assertLessEqual(max(x[4] for x in r1), 4)
                for a, b in zip(r0, r1):
                    self.assertLessEqual(b[3], a[3])
                tab.append(dict(lat=lat, gap_pct=gap, words=1024, cycles_vz_dma=r0[0][3], cycles_vz_dma_mo=r1[0][3],
                                speedup=round(r0[0][3] / r1[0][3], 2), max_outstanding=r1[0][4]))
        big = [t for t in tab if t["lat"] == 100 and t["gap_pct"] == 0][0]
        self.assertGreater(big["speedup"], 3.0)
        REC["latency_1024_words"] = tab


def tearDownModule():
    if REC:
        os.makedirs(os.path.join(ROOT, "results", "a_items"), exist_ok=True)
        with open(os.path.join(ROOT, "results", "a_items", "dma_mo_results.json"), "w") as f:
            json.dump(dict(label="HDL-SIM (Icarus) cycles; latency is a testbench model, NOT measured hardware",
                           results=REC), f, indent=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
