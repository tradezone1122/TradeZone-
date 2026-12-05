"""VOID MULTI-TOKEN ENGINE: KDA per-token snapshots and rollback (tools/vz_kimi_real.py), synthetic KDA layer with the
real VOID kernels."""
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))


def make(seed=7):
    import vz_kimi_real as R
    rng = np.random.default_rng(seed)
    H, D, kW, d = 2, 16, 4, 32
    m = object.__new__(R.KimiReal)
    m.kH, m.kD, m.kW, m.lb, m.eps, m.pos, m.full = H, D, kW, -5.0, 1e-6, 0, set()
    pk = H * D
    a = R.PFX + "layers.1.self_attn."
    W = {a + n + ".weight": (rng.standard_normal(sh) * 0.2).astype(np.float32) for n, sh in (
        ("q_proj", (pk, d)), ("k_proj", (pk, d)), ("v_proj", (pk, d)), ("g_proj", (pk, d)), ("f_a_proj", (8, d)),
        ("f_b_proj", (pk, 8)), ("b_proj", (H, d)), ("o_proj", (d, pk)), ("q_conv1d", (pk, 1, kW)),
        ("k_conv1d", (pk, 1, kW)), ("v_conv1d", (pk, 1, kW)))}
    W[a + "o_norm.weight"] = np.ones(D, np.float32)
    W[a + "A_log"] = rng.standard_normal(128).astype(np.float32) * 0.1
    W[a + "dt_bias"] = rng.standard_normal(pk).astype(np.float32) * 0.1
    m.conv = {1: np.zeros((3 * pk, kW - 1), np.float32)}
    m.S = {1: np.zeros((H, D, D), np.float32)}
    m.snap = None
    x = rng.standard_normal((4, d)).astype(np.float32)
    return m, W, x


class TestMultiToken(unittest.TestCase):
    def test_segmented_pass_identical(self):
        m1, W, x = make()
        y1 = m1.kda(1, x, W)
        m2, _, _ = make()
        m2.snap = {}
        y2 = m2.kda(1, x, W)
        np.testing.assert_array_equal(y1, y2)                        # per-token kernel calls change nothing
        np.testing.assert_array_equal(m1.S[1], m2.S[1])
        np.testing.assert_array_equal(m1.conv[1], m2.conv[1])
        self.assertEqual(len(m2.snap[1]["S"]), 4)

    def test_snapshots_match_sequential_and_rollback(self):
        mv, W, x = make()
        mv.snap = {}
        mv.kda(1, x, W)                                              # verify pass over 4 tokens
        snaps = mv.snap
        ms, _, _ = make()
        seq = []
        for t in range(4):
            seq.append(ms.kda(1, x[t:t + 1], W))
            np.testing.assert_allclose(snaps[1]["S"][t], ms.S[1], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(snaps[1]["conv"][t], ms.conv[1], rtol=1e-5, atol=1e-6)
        # rollback to 2 accepted tokens, then continue with a different token: equals the sequential path
        mv.snap_live, mv.snap_T, mv.snap_pos, mv.pos = snaps, 4, 0, 4
        mv.snap = None
        mv.rollback(2)
        self.assertEqual(mv.pos, 2)
        mr, _, _ = make()
        mr.kda(1, x[0:1], W)
        mr.kda(1, x[1:2], W)
        z = np.random.default_rng(1).standard_normal((1, x.shape[1])).astype(np.float32)
        np.testing.assert_allclose(mv.kda(1, z, W), mr.kda(1, z, W), rtol=1e-4, atol=1e-5)
        with self.assertRaises(ValueError):
            mv.snap_T = 3
            mv.rollback(0)


if __name__ == "__main__":
    unittest.main()
