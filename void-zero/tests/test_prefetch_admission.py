"""Unit tests for the cost-aware prefetch admission unit (tools/vz_prefetch_admission.py)."""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from vz_prefetch_admission import PrefetchAdmission, stall  # noqa: E402


class TestPrefetchAdmission(unittest.TestCase):
    def test_budget_bounds_admission(self):
        a = PrefetchAdmission(expert_bytes=100, p_min=0.0)
        self.assertEqual(a.budget(1.0, 450), 4)                     # 4.5 experts fit -> 4
        self.assertEqual(len(a.admit(list(range(20)), 1.0, 450)), 4)
        self.assertEqual(a.admit(list(range(20)), 0.0, 450), [])     # no window -> nothing early

    def test_learns_rank_reliability(self):
        a = PrefetchAdmission(expert_bytes=1, p_min=0.5)
        ranked = [0, 1, 2, 3]
        for _ in range(50):
            a.observe(ranked, {0, 1})                               # ranks 0,1 always right, 2,3 always wrong
        self.assertEqual(a.admit(ranked, 10.0, 1.0), [0, 1])

    def test_fifo_overissue_costs_stall(self):
        truth = set(range(16))
        issued = list(range(100, 116))                              # 16 wrong prefetches, window of 4
        self.assertEqual(stall(issued, truth, 4.0, "fifo"), 12 + 16)
        self.assertEqual(stall(issued, truth, 4.0, "cancel"), 16)
        self.assertEqual(stall([], truth, 4.0, "fifo"), 16)
        self.assertEqual(stall(list(range(4)), truth, 4.0, "fifo"), 12)


if __name__ == "__main__":
    unittest.main()
