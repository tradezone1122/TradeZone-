"""Translator: a Q8G64 matrix re-expressed as Q4 pairs for the QMV unit (tools/vz_vzx2h2.py Translator._q8_as_q4).

Checks (CPU / device-model only, no simulator):
  * the pair matrix dequantises to exactly the Q8 weights (lo * s + m + hi * 16 s = u * s + m, in float64);
  * the integer dots of the pair (lo dot + hi dot, per original group) equal the Q8 integer dots exactly, with the
    input duplicated group by group (x'[128g + i] = x'[128g + 64 + i] = x[64g + i]): the activation quantisation of
    both halves is that of the original group;
  * the QMV-unit model output on the pair is within float rounding of the Q8 result computed from the same
    integer dots (relative 1e-6);
  * a scale whose 16x overflows f16 is rejected (Unsupported), never silently wrong.
"""
import os
import sys
import types
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_a5 as A  # noqa: E402
import vz_hdl as H  # noqa: E402
import vz_vzx2h2 as X2  # noqa: E402

# _q8_as_q4 reads the translator's q8_layout (added with the split layout); these tests cover the default "group" layout
GROUP = types.SimpleNamespace(q8_layout="group")


def q8_blob(u, s, m):
    """VZM Q8G64 layout: codes [M*K] u8, pad 64, scales f16 [M*G], pad 64, mins f16 [M*G]"""
    def pad(b):
        return b + b"\0" * ((-len(b)) % 64)
    return pad(u.astype(np.uint8).tobytes()) + pad(s.astype("<f2").tobytes()) + m.astype("<f2").tobytes()


class TestQ8AsQ4Pairs(unittest.TestCase):
    def test_pair_matches_q8(self):
        rng = np.random.default_rng(5)
        M, K = 48, 256
        G = K // 64
        u = rng.integers(0, 256, (M, K))
        s = rng.uniform(1e-4, 0.05, (M, G)).astype(np.float16)
        m = (-rng.uniform(0, 4, (M, G))).astype(np.float16)
        c, mt = X2.Translator._q8_as_q4(GROUP, q8_blob(u, s, m), M, K)
        ext = c + mt
        codes, ps, pm = A.qmv_from_ext(ext, 0, len(c), M, 2 * K)
        # 1. dequantisation identity
        wq8 = (u.reshape(M, G, 64) * s.astype(np.float64)[:, :, None] + m.astype(np.float64)[:, :, None])
        wp = codes.reshape(M, 2 * G, 64) * ps.astype(np.float64)[:, :, None] + pm.astype(np.float64)[:, :, None]
        wp = wp.reshape(M, G, 2, 64).sum(axis=2)
        self.assertTrue(np.array_equal(wq8, wp))
        # 2. integer dots
        x = rng.standard_normal(K).astype(np.float32)
        xd = np.concatenate([np.concatenate([x[64 * g:64 * g + 64]] * 2) for g in range(G)])
        xq, sx, xs = H.quant_act(x)
        xqd, sxd, xsd = H.quant_act(xd)
        self.assertTrue(np.array_equal(np.repeat(sx, 2), sxd) and np.array_equal(np.repeat(xs, 2), xsd))
        d8 = np.einsum("rgk,gk->rg", u.reshape(M, G, 64).astype(np.int64), xq.reshape(G, 64).astype(np.int64))
        dp = np.einsum("rgk,gk->rg", codes.astype(np.int64), xqd.reshape(2 * G, 64).astype(np.int64))
        dp = dp.reshape(M, G, 2)
        self.assertTrue(np.array_equal(d8, dp[:, :, 0] + 16 * dp[:, :, 1]))
        # 3. device-model output vs the Q8 epilogue from the same integer dots
        y = A.qmv_model(codes, ps, pm, xd).astype(np.float64)
        ref = (d8 * (s.astype(np.float64) * sx.astype(np.float64))).sum(1) + (m.astype(np.float64) * xs).sum(1)
        self.assertLess(np.abs(y - ref).max() / np.abs(ref).max(), 1e-6)

    def test_scale_overflow_rejected(self):
        M, K = 16, 64
        u = np.zeros((M, K))
        s = np.full((M, 1), 8000.0, np.float16)              # 16 * 8000 > f16 max 65504
        m = np.zeros((M, 1), np.float16)
        with self.assertRaises(X2.Unsupported):
            X2.Translator._q8_as_q4(GROUP, q8_blob(u, s, m), M, K)


if __name__ == "__main__":
    unittest.main()
