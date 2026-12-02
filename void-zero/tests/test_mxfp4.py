#!/usr/bin/env python3
"""S3: MXFP4 (OCP Microscaling, FP4 E2M1 + E8M0 block scale) — format, kernel, models.

* dequantisation: the C engine (vz_dequant_row) is BIT-EXACT against the numpy reference for every one of the
  16 codes x 256 scales (incl. subnormal results, the NaN scale 255, +-0);
* quantiser: identical codes to an independent scalar implementation of the OCP rule on random data; exact
  round trip of representable values; ties to even; saturation; zero blocks;
* checkpoint repack (blocks / scales) without re-quantisation is identical to quantising;
* kernel: vz_matmul on MXFP4 vs float64 of the dequantised weights; results independent of the batch size;
* model: a synthetic Qwen2 imported with --wtype mxfp4 runs in the engine and as a VOID LANG program (runtime ==
  engine, bit-identical), and its logits match an F32 model whose weights ARE the dequantised MXFP4 weights;
  the loader refuses an MXFP4 LM head.

    python3 tests/test_mxfp4.py
"""
import ctypes as C
import math
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import vz_import as I  # noqa: E402
import vz_lib  # noqa: E402
from test_vz import write_tiny_qwen2  # noqa: E402
from voidc.voidc import compile_source  # noqa: E402

DT_MXFP4 = 3


class Tensor(C.Structure):
    _fields_ = [("dtype", C.c_int), ("M", C.c_int), ("K", C.c_int), ("w", C.c_void_p), ("scale", C.c_void_p),
                ("mins", C.c_void_p), ("e8", C.c_void_p)]


def lib():
    L = C.CDLL(vz_lib.LIB_PATH)
    L.vz_tensor_from_blob.argtypes = [C.POINTER(Tensor), C.c_int, C.c_char_p, C.c_int, C.c_int]
    L.vz_dequant_row.argtypes = [C.POINTER(Tensor), C.c_int, C.POINTER(C.c_float)]
    L.vz_matmul_blob.argtypes = [C.c_int, C.c_char_p, C.c_int, C.c_int, C.POINTER(C.c_float), C.c_int, C.POINTER(C.c_float)]
    return L


def c_dequant(L, blob, M, K):
    t, buf = Tensor(), C.create_string_buffer(blob, len(blob))
    assert L.vz_tensor_from_blob(C.byref(t), DT_MXFP4, buf, M, K) == 0
    out = np.empty((M, K), dtype=np.float32)
    for r in range(M):
        L.vz_dequant_row(C.byref(t), r, out[r].ctypes.data_as(C.POINTER(C.c_float)))
    return out


def scalar_quant(block):
    """independent OCP MX rule, one block, pure Python: returns (e8, codes)"""
    amax = max(abs(float(v)) for v in block)
    se = -127 if amax == 0 else max(-127, min(127, math.floor(math.log2(amax)) - 2))
    mags = [0, .5, 1, 1.5, 2, 3, 4, 6]
    codes = []
    for v in block:
        x = float(v) / 2.0 ** se
        best = min(range(8), key=lambda i: (abs(abs(x) - mags[i]), i % 2))   # nearest, ties -> even code
        codes.append(best | (8 if x < 0 and best else 0))
    return se + 127, codes


class TestMxfp4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.L = lib()

    def test_dequant_bit_exact_all_codes_and_scales(self):
        M, K = 256, 64                                          # row r: scale e8 = r, codes 0..15 repeated
        codes = np.tile(np.arange(16, dtype=np.uint8), (M, K // 16))
        packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
        e8 = np.repeat(np.arange(256, dtype=np.uint8)[:, None], K // 32, axis=1)
        blob = I.pad64(packed.tobytes()) + I.pad64(e8.tobytes())
        ref, got = I.dequant_mxfp4(blob, M, K), c_dequant(self.L, blob, M, K)
        self.assertTrue(np.array_equal(ref.view(np.uint32), got.view(np.uint32)), "bit patterns differ")
        self.assertTrue(np.isnan(got[255]).all() and not np.isnan(got[:255]).any())
        self.assertEqual(got[127, 7], 6.0)                      # 6 * 2^0
        self.assertEqual(got[0, 1], 2.0 ** -128)                # 0.5 * 2^-127: subnormal, exact
        self.assertEqual(got[254, 7], np.float32(np.inf))       # 6 * 2^127 overflows fp32 (spec: implementation-defined)
        self.assertTrue(np.signbit(got[3, 8]) and got[3, 8] == 0)   # -0

    def test_quantiser_matches_scalar_reference(self):
        rng = np.random.default_rng(5)
        w = (rng.standard_normal((24, 128)) * np.exp(rng.uniform(-8, 8, (24, 1)))).astype(np.float32)
        w[3, :32] = 0                                            # zero block
        w[4, 32:64] = 1e-39                                      # subnormal inputs
        blob, deq = I.quant_mxfp4(w)
        p = np.frombuffer(blob, np.uint8, count=24 * 64).reshape(24, 64)
        codes = np.empty((24, 128), np.uint8)
        codes[:, 0::2], codes[:, 1::2] = p & 15, p >> 4
        e8 = np.frombuffer(blob, np.uint8, count=24 * 4, offset=I.padn(24 * 64)).reshape(24, 4)
        for r in range(24):
            for b in range(4):
                se, c = scalar_quant(w[r, 32 * b:32 * b + 32])
                self.assertEqual(int(e8[r, b]), se, (r, b))
                self.assertEqual(list(codes[r, 32 * b:32 * b + 32]), c, (r, b))
        self.assertTrue(np.array_equal(deq, c_dequant(self.L, blob, 24, 128)))

    def test_quantiser_exact_ties_saturation(self):
        vals = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -.5, -1, -1.5, -2, -3, -4, -6, 0] * 4, np.float32) * 8
        _, deq = I.quant_mxfp4(vals.reshape(1, 64))
        self.assertTrue(np.array_equal(deq[0], vals))           # representable -> exact
        t = np.zeros((1, 64), np.float32)
        t[0, 0] = 6.0                                            # sets scale 2^0 (floor(log2 6) - 2 = 0)
        t[0, 1:7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5]           # exact ties between neighbours
        t[0, 7] = 5.0                                            # tie between 4 (even code) and 6 (odd code)
        _, deq = I.quant_mxfp4(t)
        self.assertEqual(list(deq[0, :8]), [6.0, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0])
        t[0, 0] = 7.5                                            # floor(log2 7.5) - 2 = 0 -> 7.5 saturates to 6
        _, deq = I.quant_mxfp4(t)
        self.assertEqual(deq[0, 0], 6.0)

    def test_checkpoint_repack_equals_quantise(self):
        rng = np.random.default_rng(2)
        w = rng.standard_normal((8, 64)).astype(np.float32)
        blob, _ = I.quant_mxfp4(w)
        p = np.frombuffer(blob, np.uint8, count=8 * 32).reshape(8, 2, 16)
        e8 = np.frombuffer(blob, np.uint8, count=16, offset=I.padn(256)).reshape(8, 2)
        self.assertEqual(I.mxfp4_from_blocks(p, e8), blob)

    def test_kernel_vs_reference_and_batch_invariance(self):
        rng = np.random.default_rng(9)
        M, K = 192, 1024
        w = rng.standard_normal((M, K)).astype(np.float32)
        blob, deq = I.quant_mxfp4(w)
        X = rng.standard_normal((7, K)).astype(np.float32)
        Y = np.empty((7, M), np.float32)
        fp = lambda a: a.ctypes.data_as(C.POINTER(C.c_float))  # noqa: E731
        self.assertEqual(self.L.vz_matmul_blob(DT_MXFP4, blob, M, K, fp(X), 7, fp(Y)), 0)
        ref = X.astype(np.float64) @ deq.astype(np.float64).T
        rel = np.linalg.norm(Y - ref) / np.linalg.norm(ref)
        self.assertLess(rel, 1e-6)
        for t in range(7):
            y1 = np.empty((1, M), np.float32)
            x1 = np.ascontiguousarray(X[t:t + 1])
            self.L.vz_matmul_blob(DT_MXFP4, blob, M, K, fp(x1), 1, fp(y1))
            self.assertTrue(np.array_equal(y1[0], Y[t]), f"T=1 vs T=7 row {t}")


class TestMxfp4Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import safetensors.numpy as st
        cls.tmp = tempfile.mkdtemp(prefix="vzmx_")
        src = os.path.join(cls.tmp, "src")
        os.makedirs(src)
        write_tiny_qwen2(src)
        cls.mx = os.path.join(cls.tmp, "tiny-mxfp4.vzm")
        I.build(src, cls.mx, "mxfp4", verify=True)
        # reference checkpoint: every weight stored as MXFP4 replaced by its dequantised value, imported as F32
        _, ents = I.read_vzm(cls.mx)
        mx_names = {e["name"] for e in ents if e["dtype"] == DT_MXFP4}
        ref = os.path.join(cls.tmp, "ref")
        os.makedirs(ref)
        for f in os.listdir(src):
            if not f.endswith(".safetensors"):
                os.symlink(os.path.join(src, f), os.path.join(ref, f))
        tensors = st.load_file(os.path.join(src, "model.safetensors"))
        cls.n_mx = 0
        for k, v in tensors.items():
            if v.ndim == 2 and k != "model.embed_tokens.weight" and k != "lm_head.weight":
                tensors[k] = I.quant_mxfp4(v.astype(np.float32))[1]
                cls.n_mx += 1
        st.save_file(tensors, os.path.join(ref, "model.safetensors"))
        cls.n_mx_vzm = len(mx_names)
        cls.ref = os.path.join(cls.tmp, "tiny-ref-f32.vzm")
        I.build(ref, cls.ref, "f32", verify=False, overrides=[("tok_embd", "q8"), ("lm_head", "q8")])
        cls.vzx = os.path.join(cls.tmp, "tiny-mxfp4.vzx")
        compile_source(open(os.path.join(ROOT, "lang", "qwen2.void")).read(), cls.vzx, model_override=cls.mx)

    def test_model_runs_and_matches_dequantised_f32(self):
        self.assertGreater(self.n_mx_vzm, 0)
        self.assertEqual(self.n_mx_vzm, self.n_mx)
        ids = [3, 17, 200, 45, 9, 311, 0, 77]
        m = vz_lib.Model(self.mx, mode=vz_lib.MODE_RAM, max_seq=32)
        a = m.forward(ids, 0, all_logits=True)
        rt = vz_lib.Runtime(self.vzx, m, max_t=16, max_seq=32)
        b = rt.run(ids, pos=0, out_all=True)
        rt.close()
        m.close()
        self.assertTrue(np.array_equal(a, b), "VOID runtime != engine")
        r = vz_lib.Model(self.ref, mode=vz_lib.MODE_RAM, max_seq=32)
        c = r.forward(ids, 0, all_logits=True)
        r.close()
        self.assertTrue(np.isfinite(a).all())
        rel = np.linalg.norm(a - c) / np.linalg.norm(c)
        self.assertLess(rel, 1e-4, f"MXFP4 model vs F32 model of the same weights: rel {rel}")
        self.assertTrue(np.array_equal(a.argmax(-1), c.argmax(-1)))

    def test_loader_refuses_mxfp4_head(self):
        data = bytearray(open(self.mx, "rb").read())
        _, ents = I.read_vzm(self.mx)
        i = next(k for k, e in enumerate(ents) if e["name"] in ("lm_head", "tok_embd"))
        off = 4096 + 192 * i + 64                               # dtype field of that tensor table entry
        data[off:off + 4] = struct.pack("<I", DT_MXFP4)
        bad = os.path.join(self.tmp, "bad.vzm")
        open(bad, "wb").write(bytes(data))
        with self.assertRaises(Exception):
            vz_lib.Model(bad, mode=vz_lib.MODE_RAM, max_seq=32)


if __name__ == "__main__":
    unittest.main(verbosity=1)
