#!/usr/bin/env python3
"""Phase 9 M1: VOID ISA v0 + runtime. Hand-assembled .vzx programs executed by the C runtime must match the
engine's own kernels bit for bit (VQMV vs vz_matmul_blob, VNORM vs vz_rmsnorm, VROPE vs vz_rope) and IEEE
float32 arithmetic for VMAP; malformed programs are rejected.

    python3 tests/test_void_isa.py
"""
import ctypes as C
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_import  # noqa: E402
import vz_lib  # noqa: E402
from voidc import vzx  # noqa: E402

VZM = "/home/user/models/vzm/olmoe-1b-7b-q4.vzm"


def fp(a):
    return a.ctypes.data_as(C.POINTER(C.c_float))


@unittest.skipUnless(os.path.exists(VZM), "OLMoE model not available")
class TestVoidISA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = vz_lib.Model(VZM, mode=vz_lib.MODE_RAM, max_seq=64)
        meta, ents = vz_import.read_vzm(VZM)
        cls.ents = {e["name"]: e for e in ents}
        cls.mm = np.memmap(VZM, dtype=np.uint8, mode="r")
        cls.tmp = tempfile.mkdtemp(prefix="vzx_")
        cls.rng = np.random.default_rng(7)

    @classmethod
    def tearDownClass(cls):
        cls.m.close()

    def blob(self, name):
        e = self.ents[name]
        return bytes(self.mm[e["offset"]:e["offset"] + e["nbytes"]]), e

    def ref_matmul(self, name, X):
        b, e = self.blob(name)
        M, K = e["shape"]
        Y = np.zeros((X.shape[0], M), np.float32)
        X = np.ascontiguousarray(X, np.float32)
        assert vz_lib.lib().vz_matmul_blob(e["dtype"], b, M, K, fp(X), X.shape[0], fp(Y)) == 0
        return Y

    def save(self, p, name):
        return p.save(os.path.join(self.tmp, name))

    def test_qmv_bit_exact_all_dtypes(self):
        for wname in ("blk.0.exp.0.w_gate", "blk.3.router", "blk.1.wq"):      # Q4G64, F32, Q4G64 dense
            e = self.ents[wname]
            M, K = e["shape"]
            for T in (1, 5, 32):
                p = vzx.Program()
                x = p.reg("x", K)
                y = p.reg("y", M)
                p.in_reg, p.out_reg = x, y
                p.ins("QMV", (y, x), (p.weight(wname),))
                p.ins("END")
                rt = vz_lib.Runtime(self.save(p, f"qmv_{T}.vzx"), self.m, max_t=64, max_seq=64)
                X = self.rng.standard_normal((T, K)).astype(np.float32)
                rt.set_input(x, X)
                out = rt.run(T=T)
                self.assertTrue(np.array_equal(out, self.ref_matmul(wname, X)), f"{wname} T={T}")
                rt.close()

    def test_qmv_last_row_q8_head(self):
        p = vzx.Program()
        x = p.reg("x", 2048)
        y = p.reg("logits", 50304, rows=vzx.ROWS_OUT)
        p.out_reg = y
        p.ins("QMV", (y, x), (p.weight("lm_head"),), flags=vzx.FLAG_LAST)
        p.ins("END")
        rt = vz_lib.Runtime(self.save(p, "head.vzx"), self.m, max_t=8, max_seq=8)
        X = self.rng.standard_normal((4, 2048)).astype(np.float32)
        rt.set_input(x, X)
        out = rt.run(T=4)
        self.assertEqual(out.shape, (1, 50304))
        self.assertTrue(np.array_equal(out, self.ref_matmul("lm_head", X[3:4])))
        rt.close()

    def test_map_ops(self):
        p = vzx.Program()
        a, b, s, m_, sm = (p.reg(n, 300) for n in ("a", "b", "sum", "mul", "silu_mul"))
        p.ins("MAP", (s, a, b), (vzx.MAP_FN["add"],))
        p.ins("MAP", (m_, a, b), (vzx.MAP_FN["mul"],))
        p.ins("MAP", (sm, a, b), (vzx.MAP_FN["silu_mul"],))
        p.ins("END")
        rt = vz_lib.Runtime(self.save(p, "map.vzx"), self.m, max_t=8, max_seq=8)
        A = self.rng.standard_normal((3, 300)).astype(np.float32) * 4
        B = self.rng.standard_normal((3, 300)).astype(np.float32)
        rt.set_input(a, A)
        rt.set_input(b, B)
        rt.run(T=3)
        self.assertTrue(np.array_equal(rt.get(s), A + B))
        self.assertTrue(np.array_equal(rt.get(m_), A * B))
        # numpy's exp is not C's expf: tolerance here; bit-exactness of silu_mul vs the engine is tested in M5
        ref = A / (np.float32(1) + np.exp(-A)) * B
        np.testing.assert_allclose(rt.get(sm), ref, rtol=2e-6, atol=1e-7)
        rt.close()

    def test_norm_rope_bit_exact(self):
        L = vz_lib.lib()
        h = self.m.h
        p = vzx.Program()
        x, y, q = p.reg("x", 2048), p.reg("y", 2048), p.reg("q", 2048)
        p.ins("NORM", (y, x), (p.weight("blk.0.attn_norm"), vzx.NORM_KIND["rms"], *vzx.Program.dbl(h.rms_eps)))
        p.ins("ROPE", (q,), (16, 128, *vzx.Program.dbl(h.rope_theta)))
        p.ins("END")
        rt = vz_lib.Runtime(self.save(p, "norm.vzx"), self.m, max_t=8, max_seq=64)
        X = self.rng.standard_normal((3, 2048)).astype(np.float32)
        Q = self.rng.standard_normal((3, 2048)).astype(np.float32)
        rt.set_input(x, X)
        rt.set_input(q, Q)
        rt.run(T=3, pos=11)
        w = np.frombuffer(self.blob("blk.0.attn_norm")[0], np.float32).copy()
        for t in range(3):
            r = np.zeros(2048, np.float32)
            L.vz_rmsnorm(fp(X[t].copy()), fp(w), 2048, h.rms_eps, fp(r))
            self.assertTrue(np.array_equal(rt.get(y)[t], r))
            qq = Q[t].copy()
            L.vz_rope(fp(qq), 16, 128, 11 + t, h.rope_theta)
            self.assertTrue(np.array_equal(rt.get(q)[t], qq))
        rt.close()

    def test_disasm_roundtrip(self):
        p = vzx.Program()
        x, y = p.reg("x", 2048), p.reg("y", 1024)
        p.ins("QMV", (y, x), (p.weight("blk.0.exp.0.w_gate"),))
        p.ins("END")
        path = self.save(p, "rt.vzx")
        r = vzx.read(path)
        self.assertEqual([i["op"] for i in r["insts"]], ["QMV", "END"])
        self.assertIn("QMV", vzx.disasm(path))
        self.assertEqual(os.path.getsize(path), r["bytes"])

    def test_malformed_programs_rejected(self):
        bad = os.path.join(self.tmp, "bad.vzx")
        open(bad, "wb").write(b"NOTAVZX" * 20)
        with self.assertRaises(RuntimeError):
            vz_lib.Runtime(bad, self.m)
        p = vzx.Program()
        x = p.reg("x", 8)
        p.ins("QMV", (x, 7), (p.weight("no.such.tensor"),))                 # register 7 does not exist
        with self.assertRaises(RuntimeError):
            vz_lib.Runtime(self.save(p, "bad2.vzx"), self.m)
        p = vzx.Program()
        x, y = p.reg("x", 8), p.reg("y", 8)
        p.ins("QMV", (y, x), (p.weight("no.such.tensor"),))
        with self.assertRaisesRegex(RuntimeError, "not found"):
            vz_lib.Runtime(self.save(p, "bad3.vzx"), self.m)
        p = vzx.Program()
        x, y = p.reg("x", 100), p.reg("y", 1024)                              # shape mismatch -> run error
        p.ins("QMV", (y, x), (p.weight("blk.0.exp.0.w_gate"),))
        p.ins("END")
        rt = vz_lib.Runtime(self.save(p, "bad4.vzx"), self.m, max_t=4, max_seq=4)
        with self.assertRaises(RuntimeError):
            rt.run(T=1)
        rt.close()

    def test_reproducible(self):
        p = vzx.Program()
        x, y = p.reg("x", 2048), p.reg("y", 1024)
        p.out_reg = y
        p.ins("QMV", (y, x), (p.weight("blk.2.exp.5.w_up"),))
        p.ins("END")
        rt = vz_lib.Runtime(self.save(p, "rep.vzx"), self.m, max_t=16, max_seq=16)
        X = self.rng.standard_normal((16, 2048)).astype(np.float32)
        rt.set_input(x, X)
        a = rt.run(T=16)
        for _ in range(5):
            rt.set_input(x, X)
            self.assertTrue(np.array_equal(rt.run(T=16), a))
        rt.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
