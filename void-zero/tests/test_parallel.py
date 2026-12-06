"""VOID MASSIVE PARALLEL: shard plan, bit-identical shard-parallel Kimi experts in the real executor, simulator
invariants."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import vz_parallel_exec as PX  # noqa: E402
from test_kimi_real import TestAsyncExpertFetch  # noqa: E402


class TestShards(unittest.TestCase):
    def test_every_row_once(self):
        for M in (1, 7, 64, 3072, 3584):
            for n in (1, 3, 16, 64, 256, 1600):
                seen = np.zeros(M, int)
                for rr in PX.shards(M, n):
                    for a, b in rr:
                        seen[a:b] += 1
                self.assertTrue((seen == 1).all(), (M, n))

    def test_fixed_placement(self):
        self.assertEqual(PX.shards(3072, 64), PX.shards(3072, 64))      # weight-stationary: same rows every call


class TestParallelExpertsInExecutor(unittest.TestCase):
    """KimiReal.ffn with ParallelExperts (n logical workers on p physical) == the serial expert path, bit for bit."""

    def test_bit_identical(self):
        fx = TestAsyncExpertFetch()
        x = np.random.default_rng(7).standard_normal((5, 64)).astype(np.float32)
        for async_ in (False, True):
            mA, W = fx._model(async_, 4, 0.0)
            yA = mA.ffn(1, x, W, {})
            for n, p in ((1, 1), (4, 2), (16, 4), (64, 4), (1600, 4)):
                mB, _ = fx._model(async_, 4, 0.0)
                mB.par = PX.ParallelExperts(n, p)
                st = {}
                yB = mB.ffn(1, x, W, st)
                np.testing.assert_array_equal(yA, yB)
                self.assertEqual(mA.routes, mB.routes)
                s = mB.par.summary()
                self.assertEqual(s["logical"], n)
                self.assertGreaterEqual(s["logical_imbalance"], 1.0)
                if p > 1:
                    self.assertGreater(s["noc_MB"], 0)


class TestDynamicRebalance(unittest.TestCase):
    """VOID ADAPTIVE COMPUTE: run-time logical -> physical mapping, bit-identical, and it routes around a slow unit."""

    def test_bit_identical_dynamic(self):
        fx = TestAsyncExpertFetch()
        x = np.random.default_rng(7).standard_normal((5, 64)).astype(np.float32)
        mA, W = fx._model(True, 4, 0.0)
        yA = mA.ffn(1, x, W, {})
        for n, p in ((4, 2), (16, 4), (64, 3), (1600, 4)):
            mB, _ = fx._model(True, 4, 0.0)
            mB.par = PX.ParallelExperts(n, p, sched="dynamic")
            yB = mB.ffn(1, x, W, {})
            np.testing.assert_array_equal(yA, yB)
            self.assertEqual(mB.par.summary()["sched"], "dynamic")

    def test_congested_unit(self):
        fx = TestAsyncExpertFetch()
        x = np.random.default_rng(7).standard_normal((5, 64)).astype(np.float32)
        out, wall = {}, {}
        for sched in ("static", "dynamic"):
            m, W = fx._model(True, 64, 0.0)
            m.par = PX.ParallelExperts(16, 4, sched=sched, phys_delay={0: 0.004})
            out[sched] = m.ffn(1, x, W, {})
            s = m.par.summary()
            wall[sched] = s["wall_s"]
        np.testing.assert_array_equal(out["static"], out["dynamic"])
        self.assertLess(wall["dynamic"], 0.8 * wall["static"], wall)


class TestParallelSim(unittest.TestCase):
    def test_invariants(self):
        out = os.path.join(tempfile.mkdtemp(), "ps.json")
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "vz_parallel_sim.py"), "--granule", "auto",
                        "--out", out], cwd=ROOT, check=True, capture_output=True)
        r = json.load(open(out))
        rows = {(x["topo"], x["strategy"], x["units"]): x for x in r["rows"]}
        for x in r["rows"]:
            self.assertLessEqual(x["parallel_efficiency"], 1.0 + 1e-9)
            self.assertGreaterEqual(x["load_imbalance"], 1.0 - 1e-9)
        lat = [rows[("hier", "shard", n)]["latency_s"] for n in (16, 64, 256, 512, 1600)]
        self.assertEqual(lat, sorted(lat, reverse=True))
        for n in (16, 64, 256, 512, 1600):                            # whole-expert placement idles on real routes
            self.assertGreater(rows[("mesh", "ep", n)]["latency_s"], rows[("mesh", "shard", n)]["latency_s"])
        self.assertGreater(rows[("mesh_unicast", "shard", 256)]["latency_s"], rows[("mesh", "shard", 256)]["latency_s"])
        self.assertTrue(all(x["bound"] == "storage" for x in r["laptop"]))   # parallel units do not fix the SSD
        self.assertGreater(r["resident_bytes_GB"]["experts"], 1000)


if __name__ == "__main__":
    unittest.main()
