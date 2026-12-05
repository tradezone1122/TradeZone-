#!/usr/bin/env python3
"""SPEED-B1: C quantiser BF16 -> Q8G64 / Q4G64 (src/vz_kimi.c vz_quant_bf16) — CPU.
  * the blob is a valid VZM tensor: vz_matmul(x) == x @ dequant(blob)^T within the int8 activation error, and the
    reported weight error equals the error recomputed from the independent numpy dequantisation (tools/vz_import.py);
  * Q4 quality: squared error <= 1.02 x the reference numpy quantiser quant_q4 (same search, slower), both measured on
    the stored blob (f16 scale / min, as the kernels dequantise);
  * Q8 codes identical to the numpy quant_q8 (same definition);
  * outlier split: an input channel kept exact (calibrated by outlier_channels) cuts the error of a massive activation;
  * bad shapes are rejected."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_import as I  # noqa: E402
import vz_kimi_pack as KP  # noqa: E402


def bf16_bits(a):
    u = np.asarray(a, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)          # round to nearest even


def bf16_f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


class TestKimiPack(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        w = rng.standard_normal((96, 512)).astype(np.float32) * 0.03
        w[3, :64] *= 40                                                       # an outlier group
        w[7, 64:128] = 0                                                      # an all-zero group
        self.u = bf16_bits(w)
        self.w = bf16_f32(self.u)
        self.x = rng.standard_normal((3, 512)).astype(np.float32)

    def test_blob_valid_and_error_consistent(self):
        for fmt in ("q8", "q4"):
            p = KP.Packed(self.u, fmt)
            d = p.dequant()
            rel = np.linalg.norm(self.w.astype(np.float64) - d) / np.linalg.norm(self.w.astype(np.float64))
            self.assertAlmostEqual(rel, p.rel_w, delta=1e-6 + 1e-4 * rel)
            y = p(self.x).astype(np.float64)
            r = self.x.astype(np.float64) @ d.T.astype(np.float64)
            self.assertLess(np.abs(y - r).max() / np.abs(r).max(), 2e-2, fmt)
            self.assertTrue(np.all(d[7, 64:128] == 0))

    def test_q4_quality_vs_numpy_reference(self):
        blob_ref, _ = I.quant_q4(self.w)
        deq = I.dequant(blob_ref, I.DT_Q4, self.w.shape)          # what the kernel uses (f16 scale / min)
        e_ref = float(((self.w.astype(np.float64) - deq) ** 2).sum())
        p = KP.Packed(self.u, "q4")
        e_c = float(((self.w.astype(np.float64) - p.dequant()) ** 2).sum())
        self.assertLessEqual(e_c, 1.02 * e_ref, (e_c, e_ref))

    def test_q8_matches_numpy(self):
        blob_ref, _ = I.quant_q8(self.w)
        blob, _ = KP.quant(self.u, "q8")
        self.assertEqual(blob, blob_ref)

    def test_outlier_split(self):
        """a massive activation channel: keeping it exact removes most of the error, and the calibration finds it"""
        x = self.x.copy()
        x[:, 77] = 80.0 * np.sqrt((x * x).mean())
        self.assertEqual(KP.outlier_channels(x, 4), [77])
        r = x.astype(np.float64) @ self.w.T.astype(np.float64)
        e = {}
        for kc in ([], [77]):
            p = KP.Packed(self.u, "q4", kc)
            e[len(kc)] = np.linalg.norm(p(x) - r) / np.linalg.norm(r)
            np.testing.assert_array_equal(p.dequant()[:, 77] if kc else 0, self.w[:, 77] if kc else 0)
        self.assertLess(e[1], 0.5 * e[0], e)

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            KP.quant(self.u[:, :500], "q4")


class TestPackStore(unittest.TestCase):
    """the one-time SSD pack: exact round trip, SHA-256 check, interrupted writes, preload and mmap modes"""

    def setUp(self):
        import tempfile
        rng = np.random.default_rng(3)
        self.w = (rng.standard_normal((96, 512)) * 0.02).astype(np.float32)
        self.u = bf16_bits(self.w)
        self.w = bf16_f32(self.u)
        self.x = rng.standard_normal((3, 512)).astype(np.float32)
        self.x[:, 9] *= 70
        self.dir = tempfile.mkdtemp(prefix="vzpk_")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_round_trip(self):
        for fmt, cols in (("q8", [9]), ("q4", [9, 100]), ("q8", [])):
            for preload in (True, False):
                st = KP.PackStore(self.dir, preload=preload)
                n = f"model.layers.1.{fmt}{len(cols)}.weight"
                p = KP.Packed(self.u, fmt, cols)
                st.put(n, p)
                self.assertTrue(st.has(n))
                q = st.get(n)
                self.assertEqual((q.fmt, q.M, q.K, list(q.cols)), (fmt, 96, 512, cols))
                np.testing.assert_array_equal(np.asarray(q.blob), p.blob)
                np.testing.assert_array_equal(q(self.x), p(self.x))           # bit-identical outputs
                self.assertEqual(q.nbytes, p.nbytes)
                self.assertTrue(st.verify(n))

    def test_corruption_detected(self):
        st = KP.PackStore(self.dir)
        n = "model.layers.2.x.weight"
        st.put(n, KP.Packed(self.u, "q8", [9]))
        f = st.path(n)
        b = bytearray(open(f, "rb").read())
        b[-100] ^= 0x10
        open(f, "wb").write(bytes(b))
        self.assertFalse(st.verify(n))
        self.assertEqual(st.verify_all(), {n: False})
        with self.assertRaises(IOError):
            KP.PackStore(self.dir, verify_on_load=True).get(n)
        open(f, "wb").write(bytes(b[:-5000]))                               # truncated file: size check
        with self.assertRaises(IOError):
            st.get(n)

    def test_interrupted_write_not_used(self):
        st = KP.PackStore(self.dir)
        n = "model.layers.3.y.weight"
        open(st.path(n) + ".part", "wb").write(b"half")
        self.assertFalse(st.has(n))
        st.put(n, KP.Packed(self.u, "q4"))
        self.assertTrue(st.has(n))
        self.assertFalse(os.path.exists(st.path(n) + ".part"))
        os.remove(st.path(n) + ".sha256")                                  # data written, checksum not: not trusted
        self.assertFalse(st.has(n))


class TestResidencyPlan(unittest.TestCase):
    """SPEED-R1 planner: never above budget, whole kinds first, routers / kv_b / vectors never planned"""

    class Fake:
        L = 3

        class hub:
            T = {}

            @classmethod
            def info(cls, n):
                return cls.T[n]

        def layer_names(self, l):
            return [n for n in self.hub.T if f"layers.{l}." in n]

    def setUp(self):
        T = self.Fake.hub.T
        T.clear()
        for l in range(3):
            p = f"m.layers.{l}."
            T[p + "self_attn.q_proj.weight"] = dict(dtype="BF16", shape=[512, 256])
            T[p + "self_attn.o_proj.weight"] = dict(dtype="BF16", shape=[256, 512])
            T[p + "mlp.up_proj.weight"] = dict(dtype="BF16", shape=[1024, 256])
            T[p + "block_sparse_moe.gate.weight"] = dict(dtype="BF16", shape=[64, 256])
            T[p + "input_layernorm.weight"] = dict(dtype="BF16", shape=[256])

    def test_budget_and_kinds(self):
        f = self.Fake()
        up = KP.q_bytes((1024, 256), "q8")
        for budget in (0, up, 3 * up, 3 * up + KP.q_bytes((512, 256), "q8"), 10 ** 9):
            pin, info = KP.plan_residency(f, budget)
            self.assertLessEqual(info["resident_bytes"], budget)
            self.assertFalse(any("gate.weight" in n or "layernorm" in n for n in pin))
        pin, _ = KP.plan_residency(f, 3 * up)
        self.assertEqual(pin, {f"m.layers.{l}.mlp.up_proj.weight" for l in range(3)})   # the largest kind, all layers
        pin, info = KP.plan_residency(f, 10 ** 9)
        self.assertEqual(len(pin), 9)
        self.assertEqual(info["resident_share"], 1.0)

    def test_q_bytes_matches_packed(self):
        rng = np.random.default_rng(1)
        u = bf16_bits((rng.standard_normal((96, 512)) * 0.02).astype(np.float32))
        for fmt in ("q8", "q4"):
            self.assertEqual(KP.Packed(u, fmt, list(range(8))).nbytes, KP.q_bytes((96, 512), fmt, 8))


if __name__ == "__main__":
    unittest.main()
