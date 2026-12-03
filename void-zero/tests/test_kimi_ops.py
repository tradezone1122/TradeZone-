#!/usr/bin/env python3
"""Kimi K3.1 operations (src/vz_kimi.c) against independent float64 numpy formulations, and the complete Kimi-structure
program (tools/vz_kimi_prog.py) on a tiny random-weight model. Definitions: vLLM commit 9ec9eff2 (see src/vz_kimi.c).
Nothing here runs the Kimi model.        python3 tests/test_kimi_ops.py
"""
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_kimi_prog as K  # noqa: E402

L, P = K.LIB, K.P
REC = {}
sig = lambda z: 1.0 / (1.0 + np.exp(-z))  # noqa: E731


def rnd(*shape, seed=0, s=1.0):
    return (np.random.default_rng(seed).standard_normal(shape) * s).astype(np.float32)


def rel(a, b):
    return float(np.abs(np.asarray(a, np.float64) - b).max() / max(np.abs(b).max(), 1e-30))


class TestKimiOps(unittest.TestCase):
    def test_situ(self):
        g, u = rnd(1000, seed=1, s=8), rnd(1000, seed=2, s=40)
        out = np.empty_like(g)
        self.assertEqual(L.vz_k_situ_mul(1000, P(g), P(u), 4.0, 25.0, P(out)), 0)
        g64, u64 = g.astype(np.float64), u.astype(np.float64)
        ref = 4 * np.tanh(g64 / 4) * sig(g64) * 25 * np.tanh(u64 / 25)
        self.assertLess(rel(out, ref), 1e-5)
        self.assertEqual(L.vz_k_situ_mul(1000, P(g), P(u), 4.0, -1.0, P(out)), 0)       # linear_beta unset
        self.assertLess(rel(out, 4 * np.tanh(g64 / 4) * sig(g64) * u64), 1e-5)
        self.assertEqual(L.vz_k_situ_mul(4, P(g), P(u), 0.0, 25.0, P(out)), -1)
        REC["situ"] = "rel < 1e-5"

    def test_conv_state(self):
        T, Cc, W = 9, 7, 4
        x, w = rnd(T, Cc, seed=3), rnd(Cc, W, seed=4)
        st = np.zeros((Cc, W - 1), np.float32)
        out = np.empty_like(x)
        self.assertEqual(L.vz_k_conv(T, Cc, W, P(x), P(w), P(st), P(out)), 0)
        pad = np.vstack([np.zeros((W - 1, Cc)), x.astype(np.float64)])
        a = np.array([[pad[t:t + W, c] @ w[c] for c in range(Cc)] for t in range(T)])
        self.assertLess(rel(out, a * sig(a)), 1e-5)
        # same result in two pieces (prefill 5 + 4 decode steps) with the carried state
        st2 = np.zeros((Cc, W - 1), np.float32)
        o1, parts = np.empty((5, Cc), np.float32), []
        L.vz_k_conv(5, Cc, W, P(np.ascontiguousarray(x[:5])), P(w), P(st2), P(o1))
        parts.append(o1)
        for t in range(5, T):
            o = np.empty((1, Cc), np.float32)
            L.vz_k_conv(1, Cc, W, P(np.ascontiguousarray(x[t:t + 1])), P(w), P(st2), P(o))
            parts.append(o)
        self.assertTrue(np.array_equal(np.vstack(parts), out))
        self.assertTrue(np.array_equal(st2, st))
        REC["conv"] = "rel < 1e-5, incremental == prefill bit-exact"

    def test_gate(self):
        T, H, D = 3, 2, 5
        gin, A, b = rnd(T, H * D, seed=5, s=3), rnd(H, seed=6), rnd(H * D, seed=7)
        g = np.empty_like(gin)
        z = gin.astype(np.float64) + b
        a = np.exp(np.repeat(A.astype(np.float64), D))
        self.assertEqual(L.vz_k_gate(T, H, D, P(gin), P(A), P(b), -5.0, P(g)), 0)
        self.assertLess(rel(g, -5 * sig(a * z)), 1e-5)
        self.assertEqual(L.vz_k_gate(T, H, D, P(gin), P(A), P(b), 0.0, P(g)), 0)
        self.assertLess(rel(g, -a * np.where(z > 20, z, np.log1p(np.exp(z)))), 1e-5)
        REC["gate"] = "bounded and softplus forms, rel < 1e-5"

    def test_norms(self):
        T, H, D = 4, 3, 8
        x, g, w = rnd(T, H * D, seed=8), rnd(T, H * D, seed=9), rnd(D, seed=10)
        y = x.copy()
        L.vz_k_l2norm(T, H, D, P(y), 1e-6)
        x3 = x.reshape(T, H, D).astype(np.float64)
        self.assertLess(rel(y.reshape(T, H, D), x3 / np.sqrt((x3 ** 2).sum(-1, keepdims=True) + 1e-6)), 1e-6)
        out = np.empty_like(x)
        L.vz_k_rmsnorm_gated(T, H, D, P(x), P(g), P(w), 1e-5, P(out))
        ref = x3 / np.sqrt((x3 ** 2).mean(-1, keepdims=True) + 1e-5) * w * sig(g.reshape(T, H, D).astype(np.float64))
        self.assertLess(rel(out.reshape(T, H, D), ref), 1e-5)
        bb = rnd(H * D, seed=11)
        w2 = rnd(H * D, seed=12)
        L.vz_k_layernorm(T, H * D, P(x), P(w2), P(bb), 1e-5, P(out))
        x64 = x.astype(np.float64)
        ref = (x64 - x64.mean(1, keepdims=True)) / np.sqrt(x64.var(1, keepdims=True) + 1e-5) * w2 + bb
        self.assertLess(rel(out, ref), 1e-5)
        REC["norms"] = "l2 / gated rms / layernorm rel < 1e-5"

    def test_attn_res(self):
        T, d, nb = 3, 16, 4
        pre, dl = rnd(T, d, seed=13), rnd(T, d, seed=14)
        blocks = rnd(T, nb, d, seed=15)
        nw, qw, ow = rnd(d, seed=16) + 1, rnd(d, seed=17), rnd(d, seed=18) + 1
        p0, b0 = pre.astype(np.float64) + dl, blocks.astype(np.float64)
        out = np.empty_like(pre)
        self.assertEqual(L.vz_k_attn_res(T, d, nb, P(pre), P(dl), P(blocks), 2, 2, P(nw), P(qw), P(ow), 1e-5, 1e-5,
                                         P(out)), 0)
        self.assertLess(rel(pre, p0), 1e-6)
        self.assertLess(rel(blocks[:, 2], p0), 1e-6)                    # block 2 written with the updated prefix
        for t in range(T):
            V = np.vstack([b0[t, 0], b0[t, 1], p0[t]])
            lg = V @ (nw * qw) / np.sqrt((V * V).mean(1) + 1e-5)
            p = np.exp(lg - lg.max())
            m = (p / p.sum()) @ V
            self.assertLess(rel(out[t], m / np.sqrt((m * m).mean() + 1e-5) * ow), 1e-5)
        # only the prefix source: softmax over one source = 1 -> mixed == prefix
        pre2 = rnd(T, d, seed=19)
        L.vz_k_attn_res(T, d, nb, P(pre2), None, P(blocks), 0, -1, P(nw), P(qw), None, 1e-5, 0.0, P(out))
        self.assertTrue(np.allclose(out, pre2, rtol=1e-6, atol=0))
        self.assertEqual(L.vz_k_attn_res(T, d, nb, P(pre2), None, P(blocks), 5, -1, P(nw), P(qw), None, 1e-5, 0.0,
                                         P(out)), -1)
        REC["attn_res"] = "rel < 1e-5, block write, single-source identity, nblk > max refused"

    def test_mla_sparse(self):
        import ctypes as C
        fp = C.POINTER(C.c_float)
        L.vz_mla.argtypes = [C.c_int] * 5 + [fp] * 5 + [C.c_int, C.c_int, C.c_float, fp]
        H, dn, dr, dv, r, n = 2, 8, 4, 8, 16, 11
        q, c, kr = rnd(1, H * (dn + dr), seed=20), rnd(n, r, seed=21), rnd(n, dr, seed=22)
        Wuk, Wuv = rnd(H * dn, r, seed=23), rnd(H * dv, r, seed=24)
        full = np.empty((1, H * dv), np.float32)
        L.vz_mla(H, dn, dr, dv, r, P(q), P(c), P(kr), P(Wuk), P(Wuv), n - 1, 1, 0.3, P(full))
        sel = np.arange(n, dtype=np.int32)[None]
        out = np.empty_like(full)
        self.assertEqual(L.vz_mla_sparse(H, dn, dr, dv, r, P(q), P(c), P(kr), P(Wuk), P(Wuv), P(sel),
                                         P(np.array([n], np.int32)), n, n - 1, 1, 0.3, P(out)), 0)
        self.assertTrue(np.array_equal(out, full), "all positions selected must equal dense MLA bit for bit")
        s3 = np.array([[1, 4, 9, -1, -1]], np.int32)
        self.assertEqual(L.vz_mla_sparse(H, dn, dr, dv, r, P(q), P(c), P(kr), P(Wuk), P(Wuv), P(s3),
                                         P(np.array([3], np.int32)), 5, n - 1, 1, 0.3, P(out)), 0)
        q64 = q.reshape(H, dn + dr).astype(np.float64)
        for h in range(H):
            K_ = c[[1, 4, 9]].astype(np.float64) @ Wuk.reshape(H, dn, r)[h].T.astype(np.float64)
            V_ = c[[1, 4, 9]].astype(np.float64) @ Wuv.reshape(H, dv, r)[h].T.astype(np.float64)
            lg = (K_ @ q64[h, :dn] + kr[[1, 4, 9]] @ q64[h, dn:]) * 0.3
            p = np.exp(lg - lg.max())
            self.assertLess(rel(out[0, h * dv:(h + 1) * dv], (p / p.sum()) @ V_), 1e-5)
        bad = np.array([[4, 1, -1, -1, -1]], np.int32)                    # not ascending
        self.assertEqual(L.vz_mla_sparse(H, dn, dr, dv, r, P(q), P(c), P(kr), P(Wuk), P(Wuv), P(bad),
                                         P(np.array([2], np.int32)), 5, n - 1, 1, 0.3, P(out)), -4)
        REC["mla_sparse"] = "== dense MLA bit-exact when all selected; non-absorbed f64 rel < 1e-5; bad selection refused"

    def test_program(self):
        res = K.main()
        self.assertLess(res["rel_err_logits_vs_f64"], 1e-4)
        self.assertTrue(res["dsa_selection_equal"])
        self.assertTrue(res["dsa_sparse_exercised"])
        self.assertTrue(res["routing_equal"])
        self.assertLess(res["rel_err_decode_vs_prefill"], 1e-4)
        REC["program"] = {k: res[k] for k in ("rel_err_logits_vs_f64", "dsa_selection_equal", "routing_equal",
                                              "rel_err_decode_vs_prefill", "argmax_equal")}


def tearDownModule():
    if REC:
        os.makedirs(os.path.join(ROOT, "results", "kimi"), exist_ok=True)
        with open(os.path.join(ROOT, "results", "kimi", "kimi_ops_tests.json"), "w") as f:
            json.dump(dict(label="MEASURED-CPU (kernels vs float64 numpy); tiny random-weight program, NOT Kimi",
                           results=REC), f, indent=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
