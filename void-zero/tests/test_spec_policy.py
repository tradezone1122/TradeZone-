#!/usr/bin/env python3
"""VOID speculative policy units (tools/vz_spec_policy.py)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import vz_spec_policy as SP  # noqa: E402

EB = 17_547_264


class TestVerifyBytes(unittest.TestCase):
    def test_union_and_resident(self):
        m = SP.VerifyByteModel(1000, EB, resident={(1, 5)})
        self.assertEqual(m.verify_bytes([{(1, 5), (1, 6)}, {(1, 6), (2, 7)}]), 1000 + 2 * EB)
        self.assertEqual(m.verify_bytes([]), 1000)


class TestByteCostDraftGate(unittest.TestCase):
    def test_first_token_kept_and_cost_rule(self):
        m = SP.VerifyByteModel(0, EB)
        g = SP.ByteCostDraftGate(m, bandwidth_Bps=2e9, time_per_token_s=30.0, score_threshold=1.0)
        self.assertTrue(g.offer(0.1, {(l, e) for l in range(10) for e in range(16)}))   # depth 1 always kept
        # a confident token that reuses every expert costs 0 bytes -> kept
        self.assertTrue(g.offer(0.99, {(l, e) for l in range(10) for e in range(16)}))
        # an unlikely token that needs many new experts: score = p*tpt/inc small -> rejected
        new = {(l, e) for l in range(90) for e in range(100, 116)}
        g2 = SP.ByteCostDraftGate(m, 2e9, 0.01, 1.0)
        g2.offer(0.9, {(0, 0)})
        self.assertFalse(g2.offer(0.05, new))
        self.assertEqual(g2.rejected, 1)

    def test_budget_and_depth(self):
        m = SP.VerifyByteModel(0, EB)
        g = SP.ByteCostDraftGate(m, 1e9, 100.0, 0.0, max_depth=2, budget_s=EB / 1e9 * 1.5)
        self.assertTrue(g.offer(1.0, {(0, 1)}))
        self.assertFalse(g.offer(1.0, {(0, 2)}))          # would exceed the 1.5-expert I/O budget
        self.assertTrue(g.offer(1.0, {(0, 1)}))           # reuse: zero cost
        self.assertFalse(g.offer(1.0, {(0, 1)}))          # depth 3 > max_depth
        with self.assertRaises(ValueError):
            SP.ByteCostDraftGate(m, 0, 1)


class TestAdaptiveDraftLength(unittest.TestCase):
    def test_picks_best_measured_and_backs_off(self):
        a = SP.AdaptiveDraftLength(cap=6, test_iters=2, set_iters=3)
        self.assertEqual(a.cands, [0, 1, 3, 6])
        speed = {0: 1.0, 1: 1.5, 3: 2.5, 6: 2.0}             # tokens per second per K (measured by the caller)
        for _ in range(8):
            k = a.k()
            a.record(speed[k] * 10, 10)
        self.assertEqual(a.phase, "set")
        self.assertEqual(a.k(), 3)
        for _ in range(3):
            a.record(1, 1)
        self.assertEqual(a.phase, "test")
        b = SP.AdaptiveDraftLength(cap=4, test_iters=1, set_iters=2)
        for _ in range(len(b.cands)):
            b.record(5 if b.k() == 0 else 1, 1)                # speculation slower: K = 0 wins
        self.assertEqual(b.k(), 0)
        self.assertEqual(b.left, 4)                          # set phase doubled (back-off)

    def test_expected_tokens(self):
        self.assertEqual(SP.expected_tokens(0.0, 5), 1.0)
        self.assertEqual(SP.expected_tokens(1.0, 5), 6.0)
        self.assertAlmostEqual(SP.expected_tokens(0.5, 1), 1.5)


if __name__ == "__main__":
    unittest.main()
