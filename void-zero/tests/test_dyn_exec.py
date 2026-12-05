"""VOID DYNAMIC EXECUTION ENGINE: graph execution is identical to in-order execution (KDA block, real VOID kernels)."""
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
sys.path.insert(0, os.path.dirname(__file__))
import vz_dyn_exec as DX  # noqa: E402
from test_multitoken import make  # noqa: E402


class TestDynExec(unittest.TestCase):
    def test_graph_basic(self):
        g = DX.Graph()
        g.add("a", lambda: 2)
        g.add("b", lambda: 3)
        g.add("c", lambda a, b: a * b, "a", "b")
        g.add("d", lambda c, a: c + a, "c", "a")
        v, tm = DX.run(g, 3)
        self.assertEqual(v["d"], 8)
        self.assertLessEqual(tm["critical_path_s"], tm["serial_s"] + 1e-9)

    def test_kda_graph_identical(self):
        for T in (1, 4):
            for workers in (1, 2, 4):
                m1, W, x = make(3)
                m2, _, _ = make(3)
                xs = x[:T]
                y1 = m1.kda(1, xs, W)
                y2 = m2.kda_graph(1, xs, W, workers)
                np.testing.assert_array_equal(y1, y2)
                np.testing.assert_array_equal(m1.S[1], m2.S[1])
                np.testing.assert_array_equal(m1.conv[1], m2.conv[1])

    def test_error_propagates(self):
        g = DX.Graph()
        g.add("a", lambda: 1 / 0)
        g.add("b", lambda a: a, "a")
        with self.assertRaises(ZeroDivisionError):
            DX.run(g, 2)


if __name__ == "__main__":
    unittest.main()
