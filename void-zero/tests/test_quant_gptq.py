#!/usr/bin/env python3
"""S7: error-feedback (GPTQ-style) Q4G64 — tools/vz_import.py quant_q4_gptq.

Checks against INDEPENDENT references (not the quantiser's own bookkeeping):
  * storage format: the blob decodes with the generic Q4G64 decoder `dequant` (the format the C kernel reads) to the
    same values the quantiser reports, up to the f16 rounding of the stored scale / min;
  * objective: on calibration inputs X with correlated columns, the layer-output error ||X (W - Ŵ)^T||_F of the
    decoded weights is lower than plain Q4G64 (RTN) and activation-aware Q4G64 with the same per-column weights;
    the error is also measured on HELD-OUT inputs drawn from the same distribution;
  * with H = identity there is nothing to feed back: GPTQ's error equals the activation-aware fit's within 2 %;
  * dead input columns (zero diagonal) are zeroed and do not produce NaN.

    python3 tests/test_quant_gptq.py
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_import as I  # noqa: E402

DT_Q4 = I.DT_Q4


def correlated_inputs(rng, n, K):
    A = rng.standard_normal((K, K)) / np.sqrt(K)
    scale = np.exp(rng.uniform(-1.5, 1.5, K))            # very different column magnitudes (outlier channels)
    return (rng.standard_normal((n, K)) @ A + 0.3 * rng.standard_normal((n, K))) * scale


def out_err(X, W, D):
    return float(np.linalg.norm(X @ (W - D).T))


class TestGptq(unittest.TestCase):
    def setUp(self):
        I._GPTQ_U.clear()

    def test_format_decodes_with_generic_decoder(self):
        r = np.random.default_rng(0)
        M, K = 48, 256
        W = (r.standard_normal((M, K)) * 0.05).astype(np.float32)
        X = correlated_inputs(r, 512, K)
        H = X.T @ X / len(X)
        blob, deq = I.quant_q4_gptq(W, H)
        ref_blob, _ = I.quant_q4(W)
        self.assertEqual(len(blob), len(ref_blob))                      # identical layout and size
        D = I.dequant(blob, DT_Q4, (M, K)).reshape(M, K)
        rel = np.abs(D - deq).max() / np.abs(W).max()
        self.assertLess(rel, 2e-3, "stored f16 scale/min must reproduce the quantiser's values")

    def test_lower_output_error_than_rtn_and_aw(self):
        r = np.random.default_rng(1)
        M, K = 64, 512
        W = (r.standard_normal((M, K)) * 0.05).astype(np.float32)
        A = r.standard_normal((K, K)) / np.sqrt(K)                      # one input distribution ...
        scale = np.exp(r.uniform(-1.5, 1.5, K))
        Xc = (r.standard_normal((2048, K)) @ A + 0.3 * r.standard_normal((2048, K))) * scale   # ... calibration
        Xh = (r.standard_normal((2048, K)) @ A + 0.3 * r.standard_normal((2048, K))) * scale   # ... held out
        H = Xc.T @ Xc / len(Xc)
        imp = (Xc ** 2).mean(0)
        d_rtn = I.dequant(I.quant_q4(W)[0], DT_Q4, (M, K)).reshape(M, K)
        d_aw = I.dequant(I.quant_q4_aw(W, imp)[0], DT_Q4, (M, K)).reshape(M, K)
        d_gq = I.dequant(I.quant_q4_gptq(W, H, imp)[0], DT_Q4, (M, K)).reshape(M, K)
        for X, name in ((Xc, "calibration"), (Xh, "held-out")):
            e_rtn, e_aw, e_gq = out_err(X, W, d_rtn), out_err(X, W, d_aw), out_err(X, W, d_gq)
            self.assertLess(e_gq, e_aw, name)
            self.assertLess(e_gq, 0.9 * e_rtn, name)

    def test_identity_hessian_equals_weighted_fit(self):
        r = np.random.default_rng(2)
        M, K = 32, 256
        W = (r.standard_normal((M, K)) * 0.05).astype(np.float32)
        X = r.standard_normal((4096, K))
        H = np.eye(K)
        d_gq = I.dequant(I.quant_q4_gptq(W, H, np.ones(K))[0], DT_Q4, (M, K)).reshape(M, K)
        d_aw = I.dequant(I.quant_q4_aw(W, np.ones(K))[0], DT_Q4, (M, K)).reshape(M, K)
        e_gq, e_aw = out_err(X, W, d_gq), out_err(X, W, d_aw)
        self.assertLess(abs(e_gq - e_aw) / e_aw, 0.02)

    def test_dead_columns(self):
        r = np.random.default_rng(3)
        M, K = 16, 128
        W = (r.standard_normal((M, K)) * 0.05).astype(np.float32)
        X = r.standard_normal((256, K))
        X[:, 5] = 0.0
        H = X.T @ X / len(X)
        blob, deq = I.quant_q4_gptq(W, H)
        D = I.dequant(blob, DT_Q4, (M, K)).reshape(M, K)
        self.assertTrue(np.isfinite(D).all())
        self.assertLess(np.abs(D[:, 5]).max(), np.abs(W).max() * 0.2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
