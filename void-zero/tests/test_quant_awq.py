#!/usr/bin/env python3
"""Phase 17: activation-aware Q4G64 quantisation (tools/vz_import.quant_q4_aw).

* same storage format as quant_q4 (identical blob size; the engine kernel decodes it unchanged);
* on synthetic data with a few dominant input channels, the output error E[(x.(w - w^))^2] on held-out activations is
  lower than with plain quant_q4;
* the engine's matmul on the AWQ blob equals the numpy dequantised matmul (format really unchanged);
* the AwqStats mapping covers every quantised matrix role.

    python3 tests/test_quant_awq.py
"""
import ctypes as C
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_import as I  # noqa: E402
import vz_lib  # noqa: E402


class TestAwq(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        cls.M, cls.K = 64, 512
        cls.w = (rng.standard_normal((cls.M, cls.K)) * 0.05).astype(np.float32)
        scale = np.ones(cls.K, np.float32)
        scale[rng.choice(cls.K, 24, replace=False)] = 12.0                 # outlier channels, as in real activations
        cls.scale = scale
        cls.x_cal = (rng.standard_normal((256, cls.K)) * scale).astype(np.float32)
        cls.x_eval = (rng.standard_normal((256, cls.K)) * scale).astype(np.float32)
        cls.imp = (cls.x_cal.astype(np.float64) ** 2).mean(0)

    def out_err(self, deq):
        y = self.x_eval @ self.w.T
        return float(((self.x_eval @ deq.T - y) ** 2).mean() / (y ** 2).mean())

    def test_same_format_size(self):
        b0, _ = I.quant_q4(self.w)
        b1, _ = I.quant_q4_aw(self.w, self.imp)
        self.assertEqual(len(b0), len(b1))

    def test_lower_output_error_on_held_out_activations(self):
        _, d0 = I.quant_q4(self.w)
        e0 = self.out_err(d0)
        for alpha in (0.5, 1.0):
            _, d1 = I.quant_q4_aw(self.w, self.imp, alpha)
            self.assertLess(self.out_err(d1), e0, f"alpha={alpha}")

    def test_uniform_importance_not_worse_than_plain(self):
        _, d0 = I.quant_q4(self.w)
        _, d1 = I.quant_q4_aw(self.w, np.ones(self.K))
        e_plain = float(((d0 - self.w) ** 2).mean())
        e_aw = float(((d1 - self.w) ** 2).mean())
        self.assertLessEqual(e_aw, e_plain * 1.02)          # same objective up to the 1e-3 floor and wider shrink grid

    def test_engine_kernel_reads_awq_blob(self):
        blob, deq = I.quant_q4_aw(self.w, self.imp)
        L = vz_lib.lib()
        x = np.ascontiguousarray(self.x_eval[:4])
        y = np.zeros((4, self.M), np.float32)
        rc = L.vz_matmul_blob(2, blob, self.M, self.K, x.ctypes.data_as(C.POINTER(C.c_float)), 4,
                              y.ctypes.data_as(C.POINTER(C.c_float)))
        self.assertEqual(rc, 0)
        ref = x.astype(np.float64) @ deq.T.astype(np.float64)
        rel = np.linalg.norm(y - ref) / np.linalg.norm(ref)
        self.assertLess(rel, 0.02)                           # int8 activation quantisation of the kernel

    def test_stats_mapping_roles(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "s.npz")
        K, F = 8, 16
        z = {}
        for nm, n in [("blk.0.attn_in", K), ("blk.0.wo_in", K), ("blk.0.ffn_in", K), ("blk.0.exp.3.x", K),
                      ("blk.0.exp.3.h", F), ("blk.0.exp.5.h", F), ("head_in", K)]:
            z[nm + "|ms"] = np.ones(n, np.float32)
            z[nm + "|n"] = np.array(100)
        np.savez(p, **z)
        s = I.AwqStats(p)
        for name in ("blk.0.wq", "blk.0.wk", "blk.0.wv", "blk.0.wo", "blk.0.exp.3.w_gate", "blk.0.exp.3.w_up",
                     "blk.0.exp.3.w_down", "lm_head"):
            self.assertIsNotNone(s(name), name)
        self.assertEqual(s.alpha("blk.0.exp.3.w_down"), 0.5)
        self.assertEqual(s.alpha("blk.0.wq"), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=1)
