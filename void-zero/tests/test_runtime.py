"""VOID RUNTIME + VOID DISTRIBUTED MEMORY (directive f): fault -> restore last checkpoint -> retry gives the
uninterrupted result; Q4 adoption refused for roles that failed the measured gate; prefetch accuracy summary;
placement invariants (every row owned once, capacity, hottest first, SSD only as last tier) on a synthetic table and
on the exact Kimi K3.1 tensor index when its headers are present."""
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from test_multitoken import make  # noqa: E402


class Hub:
    def __init__(self):
        self.b = 0

    def stats(self):
        return dict(bytes=self.b)


def stub_factory(fail_at=None):
    """real KimiReal KDA layer (real kernels) behind the runtime's model interface; optional injected fault"""
    def f(max_seq):
        m, W, x = make()
        m.cache, m.trace, m.hub, m.calls = {}, [], Hub(), 0

        def forward(toks, stop_after=None):
            m.calls += 1
            if fail_at is not None and m.calls == fail_at:
                m.S[1] += 1.0                                              # state corrupted by a half-done step
                raise IOError("injected: storage read failed")
            xs = x[np.asarray(toks) % len(x)]
            y = m.kda(1, xs, W)
            m.pos += len(toks)
            m.hub.b += 1000 * len(toks)
            m.trace.append(dict(experts=4, pf_issued=2, pf_hits=1, pf_wasted=1, pf_cancelled=0,
                                expert_fetch_s=0.01))
            return y
        m.forward = forward
        return m
    return f


class TestRuntime(unittest.TestCase):
    def test_fault_resume_identical(self):
        import vz_kimi_runtime as V
        a = V.VoidRuntime(model_factory=stub_factory(), checkpoint=os.path.join(tempfile.mkdtemp(), "ck"))
        oa = a.run([0, 1], [2, 3, 1])
        b = V.VoidRuntime(model_factory=stub_factory(fail_at=3), checkpoint=os.path.join(tempfile.mkdtemp(), "ck"))
        ob = b.run([0, 1], [2, 3, 1])
        for x, y in zip(oa, ob):
            np.testing.assert_array_equal(x, y)
        r = b.report()
        self.assertEqual(r["resumes"], 1)
        self.assertEqual(len(r["errors"]), 1)
        self.assertIn("injected", r["errors"][0]["error"])
        self.assertEqual([p["out_sha256"] for p in a.phases], [p["out_sha256"] for p in b.phases])

    def test_fault_without_checkpoint_raises(self):
        import vz_kimi_runtime as V
        rt = V.VoidRuntime(model_factory=stub_factory(fail_at=1))
        with self.assertRaises(IOError):
            rt.run([0], [])

    def test_precision_gate_enforced(self):
        import vz_kimi_runtime as V
        pc = os.path.join(ROOT, "results", "kimi_k31", "precision_check.json")
        if not os.path.exists(pc):
            self.skipTest("precision_check.json not present")
        p = V.PrecisionPolicy(pc, adopt=["attn.gate"])
        self.assertEqual(list(p.fmt_map().values()), ["q4"])
        with self.assertRaises(ValueError):
            V.PrecisionPolicy(pc, adopt=["moe.shared_expert"])            # failed the measured gate
        self.assertEqual(V.PrecisionPolicy(pc).fmt_map(), {})              # nothing adopted by default

    def test_pf_summary(self):
        import vz_kimi_runtime as V
        s = V.pf_summary([dict(experts=10, pf_issued=4, pf_hits=3, pf_wasted=1, pf_cancelled=0), dict(experts=8)],
                         eb=100)
        self.assertEqual((s["precision"], s["recall"], s["wasted_bytes"]), (0.75, 0.3, 100))


class TestDistMem(unittest.TestCase):
    def table(self):
        T = {"language_model.model.layers.1.self_attn.q_proj.weight": ((1024, 64), 1024 * 64 * 2),
             "language_model.model.layers.1.input_layernorm.weight": ((64,), 256)}
        for e in range(8):
            T[f"language_model.model.layers.1.block_sparse_moe.experts.{e}.w1.weight_packed"] = ((512, 32), 512 * 32)
        return T

    def test_invariants_and_spill_order(self):
        import vz_dist_mem as D
        T = self.table()
        heat = {(1, e): (8 - e) / 8 for e in range(8)}                     # expert 0 hottest
        big = D.Placement(T, 16, 10 ** 9, 10 ** 9, heat=heat)
        big.check(T)
        self.assertTrue(all(d["tier"] == "unit" for d in big.loc.values()))
        self.assertEqual(big.summary()["duplicated_matrix_bytes"], 0)
        sh = big.where("language_model.model.layers.1.self_attn.q_proj.weight")["shards"]
        self.assertEqual(sum(b - a for _, a, b in sh), 1024)
        # small units: dense first, then hottest experts; the rest to host, then SSD
        unit = (1024 * 64 * 2 + 3 * 512 * 32) // 16 + 256 + 64
        p = D.Placement(T, 16, unit, 2 * 512 * 32, heat=heat)
        p.check(T)
        tier = {e: p.where(f"language_model.model.layers.1.block_sparse_moe.experts.{e}.w1.weight_packed")["tier"]
                for e in range(8)}
        self.assertEqual([tier[e] for e in range(8)], ["unit"] * 3 + ["host"] * 2 + ["ssd"] * 3)
        mv = p.token_movement(list(T), dict(unit=100, host=50, ssd=7))
        self.assertEqual(mv["ssd_bytes"], 3 * 512 * 32)
        self.assertGreater(mv["ssd_s"] * 7, 0)

    def test_real_kimi_index(self):
        import vz_dist_mem as D
        import vz_kimi_hub as H
        try:
            hub = H.KimiHub()
        except Exception as e:                                             # headers not cached here
            self.skipTest(str(e))
        T = D.kimi_tensors(hub)
        self.assertGreater(len(T), 400000)
        p = D.Placement(T, 256, 8 * 10 ** 9, 0)
        p.check(T)
        self.assertEqual(p.summary()["bytes_GB"]["ssd"], 0.0)


if __name__ == "__main__":
    unittest.main()
