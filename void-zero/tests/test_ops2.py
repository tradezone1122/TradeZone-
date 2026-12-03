#!/usr/bin/env python3
"""S4: operations of recent model families (VZX v2): linear attention (state update / scan, gated delta rule),
multi-head latent attention with a latent KV cache, DSA sparse attention, sigmoid routing, shared experts.

Every kernel in src/vz_ops2.c is checked against an INDEPENDENT numpy formulation in float64 (not a transcription of
the C loop):
  * linear attention  : matrix form S <- (I - b k k^T) diag(a) S + b k v^T, and for mode 0 the parallel (non-recurrent)
                        form o_t = sum_s (q_t . (prod decay) k_s) v_s
  * MLA               : the NON-absorbed form (k_nope = c W_UK^T, v = c W_UV^T, ordinary attention)
  * sparse attention  : dense attention with a -inf mask outside the selected positions
  * sigmoid routing   : the grouped top-k procedure written with numpy sort / argsort
and then end to end through VZX v2 programs in the VOID runtime (state kept across runs, caches, error handling).

    python3 tests/test_ops2.py
"""
import ctypes as C
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import vz_import as I  # noqa: E402
import vz_lib  # noqa: E402
from voidc import vzx  # noqa: E402

L = vz_lib.lib()
fp = C.POINTER(C.c_float)
ip = C.POINTER(C.c_int32)
L.vz_linattn.argtypes = [C.c_int] * 4 + [fp] * 6 + [C.c_int, fp]
L.vz_mla.argtypes = [C.c_int] * 5 + [fp] * 5 + [C.c_int, C.c_int, C.c_float, fp]
L.vz_dsa_select.argtypes = [C.c_int, C.c_int, fp, fp, fp, C.c_int, C.c_int, C.c_int, ip, ip]
L.vz_sparse_attend.argtypes = [C.c_int] * 3 + [fp] * 3 + [ip, ip, C.c_int, C.c_int, fp]
L.vz_route_sigmoid.argtypes = [C.c_int] * 3 + [fp, fp, C.c_int, C.c_int, C.c_int, C.c_float, ip, fp]


def P(a):
    if a is None:
        return None
    return a.ctypes.data_as(ip if a.dtype == np.int32 else fp)


def f32(*shape, rng, s=1.0):
    return (rng.standard_normal(shape) * s).astype(np.float32)


# ------------------------------------------------------------------ independent references (float64)
def ref_linattn(H, dk, dv, mode, q, k, v, g, beta, S0=None):
    T = q.shape[0]
    S = np.zeros((H, dk, dv)) if S0 is None else S0.astype(np.float64).copy()
    o = np.zeros((T, H * dv))
    for t in range(T):
        for h in range(H):
            qt, kt = q[t, h * dk:(h + 1) * dk].astype(np.float64), k[t, h * dk:(h + 1) * dk].astype(np.float64)
            vt = v[t, h * dv:(h + 1) * dv].astype(np.float64)
            A = np.diag(np.exp(g[t, h * dk:(h + 1) * dk].astype(np.float64))) if g is not None else np.eye(dk)
            if mode == 0:
                S[h] = A @ S[h] + np.outer(kt, vt)
            else:
                b = float(beta[t, h])
                S[h] = (np.eye(dk) - b * np.outer(kt, kt)) @ (A @ S[h]) + b * np.outer(kt, vt)
            o[t, h * dv:(h + 1) * dv] = S[h].T @ qt
    return o, S


def ref_linattn_parallel(H, dk, dv, q, k, v, g):
    """mode 0 without recurrence: o_t = sum_{s<=t} sum_i q_t[i] k_s[i] prod_{r=s+1..t} a_r[i] v_s"""
    T = q.shape[0]
    o = np.zeros((T, H * dv))
    lg = np.zeros((T, H * dk)) if g is None else g.astype(np.float64)
    cum = np.cumsum(lg, axis=0)                          # sum_{r<=t} log a_r
    for h in range(H):
        sl = slice(h * dk, (h + 1) * dk)
        for t in range(T):
            w = q[t, sl].astype(np.float64)[None, :] * k[:t + 1, sl].astype(np.float64) * np.exp(cum[t, sl][None, :] - cum[:t + 1, sl])
            o[t, h * dv:(h + 1) * dv] = w.sum(1) @ v[:t + 1, h * dv:(h + 1) * dv].astype(np.float64)
    return o


def ref_mla(H, dn, dr, dv, q, c, kr, Wuk, Wuv, pos, T, scale):
    n = pos + T
    c64, kr64 = c[:n].astype(np.float64), kr[:n].astype(np.float64) if dr else np.zeros((n, 0))
    out = np.zeros((T, H * dv))
    for h in range(H):
        Kn = c64 @ Wuk[h * dn:(h + 1) * dn].astype(np.float64).T        # [n][dn]
        Vh = c64 @ Wuv[h * dv:(h + 1) * dv].astype(np.float64).T        # [n][dv]
        K = np.concatenate([Kn, kr64], 1)
        for t in range(T):
            qq = q[t, h * (dn + dr):(h + 1) * (dn + dr)].astype(np.float64)
            s = K[:pos + t + 1] @ qq * scale
            p = np.exp(s - s.max())
            p /= p.sum()
            out[t, h * dv:(h + 1) * dv] = p @ Vh[:pos + t + 1]
    return out


def ref_dsa(nh, nkv, hd, HI, dI, q, Kc, Vc, qI, wI, kI, pos, T, topk):
    out = np.zeros((T, nh * hd))
    sels = []
    for t in range(T):
        p = pos + t
        d = np.einsum("hi,si->hs", qI[t].reshape(HI, dI).astype(np.float64), kI[:p + 1].astype(np.float64))
        I_ = (wI[t].astype(np.float64)[:, None] * np.maximum(d, 0)).sum(0)
        sel = np.sort(np.argsort(-I_, kind="stable")[:topk])
        sels.append(sel)
        mask = np.full(p + 1, -np.inf)
        mask[sel] = 0
        for h in range(nh):
            kh = h // (nh // nkv)
            s = Kc[:p + 1, kh * hd:(kh + 1) * hd].astype(np.float64) @ q[t, h * hd:(h + 1) * hd].astype(np.float64) / np.sqrt(hd) + mask
            w = np.exp(s - s.max())
            w /= w.sum()
            out[t, h * hd:(h + 1) * hd] = w @ Vc[:p + 1, kh * hd:(kh + 1) * hd].astype(np.float64)
    return out, sels


def ref_sroute(logits, bias, k, n_group, topk_group, norm, scale):
    T, E = logits.shape
    s = 1 / (1 + np.exp(-logits.astype(np.float64)))
    ch = s + (0 if bias is None else bias.astype(np.float64))
    ids, ws = np.zeros((T, k), np.int32), np.zeros((T, k))
    for t in range(T):
        c = ch[t].copy()
        if n_group > 1:
            gsc = np.sort(c.reshape(n_group, -1), axis=1)[:, -2:].sum(1)
            keep = np.argsort(-gsc, kind="stable")[:topk_group]
            m = np.zeros(n_group, bool)
            m[keep] = True
            c[~np.repeat(m, E // n_group)] = -np.inf
        sel = np.argsort(-c, kind="stable")[:k]
        w = s[t, sel]
        if norm:
            w = w / w.sum()
        ids[t], ws[t] = sel, w * scale
    return ids, ws


class TestKernels(unittest.TestCase):
    def test_linear_attention_vs_matrix_form(self):
        rng = np.random.default_rng(1)
        for mode in (0, 1):
            for use_g in (False, True):
                H, dk, dv, T = 3, 8, 5, 13
                q, k, v = f32(T, H * dk, rng=rng), f32(T, H * dk, rng=rng, s=0.3), f32(T, H * dv, rng=rng)
                g = (-np.abs(f32(T, H * dk, rng=rng, s=0.2))) if use_g else None
                beta = rng.uniform(0.1, 0.9, (T, H)).astype(np.float32)
                S = np.zeros((H, dk, dv), np.float32)
                o = np.zeros((T, H * dv), np.float32)
                self.assertEqual(L.vz_linattn(H, dk, dv, mode, P(S), P(q), P(k), P(v), P(g), P(beta) if mode else None, T, P(o)), 0)
                ro, rS = ref_linattn(H, dk, dv, mode, q, k, v, g, beta)
                np.testing.assert_allclose(o, ro, rtol=2e-4, atol=2e-5)
                np.testing.assert_allclose(S, rS, rtol=2e-4, atol=2e-5)

    def test_linear_attention_parallel_form(self):
        rng = np.random.default_rng(2)
        H, dk, dv, T = 2, 6, 4, 20
        q, k, v = f32(T, H * dk, rng=rng), f32(T, H * dk, rng=rng, s=0.3), f32(T, H * dv, rng=rng)
        g = -np.abs(f32(T, H * dk, rng=rng, s=0.1))
        S, o = np.zeros((H, dk, dv), np.float32), np.zeros((T, H * dv), np.float32)
        L.vz_linattn(H, dk, dv, 0, P(S), P(q), P(k), P(v), P(g), None, T, P(o))
        np.testing.assert_allclose(o, ref_linattn_parallel(H, dk, dv, q, k, v, g), rtol=2e-4, atol=2e-5)

    def test_state_scan_equals_state_updates(self):
        """the scan over T tokens is bit-identical to T single-token state updates"""
        rng = np.random.default_rng(3)
        H, dk, dv, T = 2, 16, 16, 9
        q, k, v = f32(T, H * dk, rng=rng), f32(T, H * dk, rng=rng, s=0.25), f32(T, H * dv, rng=rng)
        g, beta = -np.abs(f32(T, H * dk, rng=rng, s=0.1)), rng.uniform(0, 1, (T, H)).astype(np.float32)
        S1, o1 = np.zeros((H, dk, dv), np.float32), np.zeros((T, H * dv), np.float32)
        L.vz_linattn(H, dk, dv, 1, P(S1), P(q), P(k), P(v), P(g), P(beta), T, P(o1))
        S2, o2 = np.zeros((H, dk, dv), np.float32), np.zeros((T, H * dv), np.float32)
        for t in range(T):
            ot = np.zeros((1, H * dv), np.float32)
            L.vz_linattn(H, dk, dv, 1, P(S2), P(np.ascontiguousarray(q[t:t + 1])), P(np.ascontiguousarray(k[t:t + 1])),
                         P(np.ascontiguousarray(v[t:t + 1])), P(np.ascontiguousarray(g[t:t + 1])),
                         P(np.ascontiguousarray(beta[t:t + 1])), 1, P(ot))
            o2[t] = ot[0]
        self.assertTrue(np.array_equal(o1, o2) and np.array_equal(S1, S2))

    def test_linear_attention_stability_and_errors(self):
        rng = np.random.default_rng(4)
        H, dk, dv, T = 1, 32, 32, 2000
        # delta rule with unit-norm keys and beta in (0, 1]: the state stays bounded over a long scan
        k = f32(T, dk, rng=rng)
        k /= np.linalg.norm(k, axis=1, keepdims=True)
        q, v = f32(T, dk, rng=rng), f32(T, dv, rng=rng)
        beta = rng.uniform(0.5, 1.0, (T, 1)).astype(np.float32)
        S, o = np.zeros((H, dk, dv), np.float32), np.zeros((T, dv), np.float32)
        self.assertEqual(L.vz_linattn(H, dk, dv, 1, P(S), P(q), P(k), P(v), None, P(beta), T, P(o)), 0)
        self.assertLess(np.abs(S).max(), 50.0)
        # plain linear attention without decay on large inputs overflows: reported (-3), not silently returned
        big = np.full((400, dk), 1e18, np.float32)
        S, o = np.zeros((H, dk, dv), np.float32), np.zeros((400, dv), np.float32)
        self.assertEqual(L.vz_linattn(H, dk, dv, 0, P(S), P(big), P(big), P(big[:, :dv].copy()), None, None, 400, P(o)), -3)
        # bad arguments
        self.assertEqual(L.vz_linattn(H, dk, dv, 1, P(S), P(q), P(k), P(v), None, None, 1, P(o)), -1)   # delta w/o beta
        self.assertEqual(L.vz_linattn(H, dk, dv, 2, P(S), P(q), P(k), P(v), None, None, 1, P(o)), -1)

    def test_mla_absorbed_vs_nonabsorbed(self):
        rng = np.random.default_rng(5)
        for dr in (0, 4):
            H, dn, dv, r, pos, T = 4, 8, 6, 12, 5, 7
            n = pos + T
            c, kr = f32(n, r, rng=rng), f32(n, max(dr, 1), rng=rng)
            q = f32(T, H * (dn + dr), rng=rng)
            Wuk, Wuv = f32(H * dn, r, rng=rng, s=0.3), f32(H * dv, r, rng=rng, s=0.3)
            out = np.zeros((T, H * dv), np.float32)
            sc = 1 / np.sqrt(dn + dr)
            self.assertEqual(L.vz_mla(H, dn, dr, dv, r, P(q), P(c), P(kr), P(Wuk), P(Wuv), pos, T, C.c_float(sc), P(out)), 0)
            np.testing.assert_allclose(out, ref_mla(H, dn, dr, dv, q, c, kr[:, :dr], Wuk, Wuv, pos, T, sc), rtol=2e-4, atol=2e-5)

    def test_mla_extreme_scores_stable(self):
        rng = np.random.default_rng(6)
        H, dn, dr, dv, r, T = 2, 4, 2, 4, 8, 6
        c, kr = f32(T, r, rng=rng, s=30), f32(T, dr, rng=rng, s=30)
        q = f32(T, H * (dn + dr), rng=rng, s=30)
        Wuk, Wuv = f32(H * dn, r, rng=rng), f32(H * dv, r, rng=rng)
        out = np.zeros((T, H * dv), np.float32)
        L.vz_mla(H, dn, dr, dv, r, P(q), P(c), P(kr), P(Wuk), P(Wuv), 0, T, C.c_float(1 / np.sqrt(6)), P(out))
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(out, ref_mla(H, dn, dr, dv, q, c, kr, Wuk, Wuv, 0, T, 1 / np.sqrt(6)), rtol=1e-3, atol=1e-2)

    def test_dsa_select_and_sparse_attention(self):
        rng = np.random.default_rng(7)
        nh, nkv, hd, HI, dI, pos, T, topk = 4, 2, 8, 3, 6, 20, 5, 7
        n = pos + T
        Kc, Vc = f32(n, nkv * hd, rng=rng), f32(n, nkv * hd, rng=rng)
        q, qI, wI, kI = f32(T, nh * hd, rng=rng), f32(T, HI * dI, rng=rng), np.abs(f32(T, HI, rng=rng)), f32(n, dI, rng=rng)
        sel, ns = np.zeros((T, topk), np.int32), np.zeros(T, np.int32)
        self.assertEqual(L.vz_dsa_select(HI, dI, P(qI), P(wI), P(kI), pos, T, topk, P(sel), P(ns)), 0)
        out = np.zeros((T, nh * hd), np.float32)
        self.assertEqual(L.vz_sparse_attend(nh, nkv, hd, P(q), P(Kc), P(Vc), P(sel), P(ns), topk, T, P(out)), 0)
        ro, rsel = ref_dsa(nh, nkv, hd, HI, dI, q, Kc, Vc, qI, wI, kI, pos, T, topk)
        for t in range(T):
            self.assertEqual(sel[t, :ns[t]].tolist(), rsel[t].tolist())
        np.testing.assert_allclose(out, ro, rtol=2e-4, atol=2e-5)

    def test_dsa_short_context_selects_all(self):
        rng = np.random.default_rng(8)
        HI, dI, T, topk = 2, 4, 5, 16
        qI, wI, kI = f32(T, HI * dI, rng=rng), f32(T, HI, rng=rng), f32(T, dI, rng=rng)
        sel, ns = np.zeros((T, topk), np.int32), np.zeros(T, np.int32)
        L.vz_dsa_select(HI, dI, P(qI), P(wI), P(kI), 0, T, topk, P(sel), P(ns))
        self.assertEqual(ns.tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(sel[4, :5].tolist(), [0, 1, 2, 3, 4])
        self.assertTrue((sel[0, 1:] == -1).all())

    def test_sigmoid_routing(self):
        rng = np.random.default_rng(9)
        for (E, k, ng, tg, norm, scale, use_b) in [(64, 6, 1, 1, True, 2.5, True), (64, 8, 8, 4, True, 2.827, True),
                                                   (32, 4, 4, 2, False, 1.0, False), (16, 16, 1, 1, True, 1.0, True)]:
            T = 11
            lg = f32(T, E, rng=rng, s=2)
            b = f32(E, rng=rng, s=0.5) if use_b else None
            ids, w = np.zeros((T, k), np.int32), np.zeros((T, k), np.float32)
            self.assertEqual(L.vz_route_sigmoid(T, E, k, P(lg), P(b), ng, tg, int(norm), C.c_float(scale), P(ids), P(w)), 0)
            rid, rw = ref_sroute(lg, b, k, ng, tg, norm, scale)
            self.assertTrue(np.array_equal(ids, rid), (E, k, ng))
            np.testing.assert_allclose(w, rw, rtol=1e-5)
        bad = np.zeros((1, 10), np.float32)
        o_i, o_w = np.zeros((1, 4), np.int32), np.zeros((1, 4), np.float32)
        self.assertEqual(L.vz_route_sigmoid(1, 10, 4, P(bad), None, 3, 1, 1, C.c_float(1), P(o_i), P(o_w)), -1)   # E % groups
        self.assertEqual(L.vz_route_sigmoid(1, 10, 11, P(bad), None, 1, 1, 1, C.c_float(1), P(o_i), P(o_w)), -1)  # k > E


# ------------------------------------------------------------------ end to end through VZX v2 programs
class TestVzxV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_vz import write_tiny_olmoe
        cls.tmp = tempfile.mkdtemp(prefix="ops2_")
        d = os.path.join(cls.tmp, "m")
        os.makedirs(d)
        write_tiny_olmoe(d)
        base = os.path.join(cls.tmp, "base.vzm")
        I.build(d, base, "f32", verify=False)
        rng = np.random.default_rng(10)
        cls.H, cls.dn, cls.dr, cls.dv, cls.r = 4, 8, 4, 6, 16
        cls.Wuk, cls.Wuv = f32(cls.H * cls.dn, cls.r, rng=rng, s=0.3), f32(cls.H * cls.dv, cls.r, rng=rng, s=0.3)
        cls.bias = f32(8, rng=rng, s=0.3)
        cls.vzm = os.path.join(cls.tmp, "ext.vzm")
        I.add_tensors(base, cls.vzm, {"t.mla.w_uk": cls.Wuk, "t.mla.w_uv": cls.Wuv, "t.router.bias": cls.bias})
        cls.model = vz_lib.Model(cls.vzm, mode=vz_lib.MODE_RAM, max_seq=64)

    @classmethod
    def tearDownClass(cls):
        cls.model.close()

    def prog(self, build, topk=1):
        p = vzx.Program(topk=topk)
        build(p)
        path = os.path.join(self.tmp, f"p{np.random.randint(1 << 30)}.vzx")
        p.save(path)
        return path

    def test_version_and_compat(self):
        def b(p):
            x = p.reg("x", 4)
            p.in_reg = p.out_reg = x
            p.ins("MAP", (x, x), (vzx.MAP_FN["copy"],))
            p.ins("END")
        path = self.prog(b)
        self.assertEqual(vzx.read(path)["version"], 0)   # programs without v2 opcodes stay v0
        # a v2 opcode in a program that claims version 1 is refused
        def b2(p):
            o, q, k, v = p.reg("o", 4), p.reg("q", 4), p.reg("k", 4), p.reg("v", 4)
            p.in_reg, p.out_reg = q, o
            p.ins("LATT", (o, q, k, v), (0, 1, 4 | 4 << 16, 0))
            p.ins("END")
            p.version = 1
        with self.assertRaises(RuntimeError):
            vz_lib.Runtime(self.prog(b2), self.model, max_t=8, max_seq=32)

    def test_latt_program_state_across_runs(self):
        H, dk, dv = 2, 4, 3
        def b(p):
            o, q, k, v = p.reg("o", H * dv), p.reg("q", H * dk), p.reg("k", H * dk), p.reg("v", H * dv)
            g, be = p.reg("g", H * dk), p.reg("beta", H)
            p.in_reg, p.out_reg = q, o
            p.ins("LATT", (o, q, k, v, g, be), (3, H, dk | dv << 16, 1))
            p.ins("END")
        rt = vz_lib.Runtime(self.prog(b), self.model, max_t=8, max_seq=32)
        rng = np.random.default_rng(11)
        T = 10
        q, k, v = f32(T, H * dk, rng=rng), f32(T, H * dk, rng=rng, s=0.4), f32(T, H * dv, rng=rng)
        g, beta = -np.abs(f32(T, H * dk, rng=rng, s=0.1)), rng.uniform(0.2, 0.9, (T, H)).astype(np.float32)
        ref, _ = ref_linattn(H, dk, dv, 1, q, k, v, g, beta)
        got = []
        for a, bnd in ((0, 6), (6, 8), (8, 10)):            # prefill 6, then 2, then 2 tokens: state carried
            for reg, arr in zip((1, 2, 3, 4, 5), (q, k, v, g, beta)):
                rt.set_input(reg, np.ascontiguousarray(arr[a:bnd]))
            got.append(rt.run(T=bnd - a, pos=a, out_all=True))
        np.testing.assert_allclose(np.concatenate(got), ref, rtol=2e-4, atol=2e-5)
        with self.assertRaises(RuntimeError):            # state is at 10: asking for position 5 is refused
            rt.run(T=1, pos=5)
        for reg, arr in zip((1, 2, 3, 4, 5), (q, k, v, g, beta)):   # pos 0 resets the state
            rt.set_input(reg, np.ascontiguousarray(arr[:6]))
        np.testing.assert_allclose(rt.run(T=6, pos=0, out_all=True), ref[:6], rtol=2e-4, atol=2e-5)
        rt.close()

    def test_mla_program_latent_cache(self):
        H, dn, dr, dv, r = self.H, self.dn, self.dr, self.dv, self.r
        def b(p):
            o, q, c, kr = p.reg("o", H * dv), p.reg("q", H * (dn + dr)), p.reg("c", r), p.reg("kr", dr)
            p.in_reg, p.out_reg = q, o
            p.ins("MLA", (o, q, c, kr), (1, H | dv << 16, dn | dr << 16, p.weight("t.mla.w_uk") | p.weight("t.mla.w_uv") << 16))
            p.ins("END")
        rt = vz_lib.Runtime(self.prog(b), self.model, max_t=8, max_seq=32)
        rng = np.random.default_rng(12)
        T = 9
        q, c, kr = f32(T, H * (dn + dr), rng=rng), f32(T, r, rng=rng), f32(T, dr, rng=rng)
        got = []
        for a, bnd in ((0, 5), (5, 6), (6, 9)):
            for reg, arr in zip((1, 2, 3), (q, c, kr)):
                rt.set_input(reg, np.ascontiguousarray(arr[a:bnd]))
            got.append(rt.run(T=bnd - a, pos=a, out_all=True))
        ref = ref_mla(H, dn, dr, dv, q, c, kr, self.Wuk, self.Wuv, 0, T, 1 / np.sqrt(dn + dr))
        np.testing.assert_allclose(np.concatenate(got), ref, rtol=2e-4, atol=2e-5)
        st = rt.stats()
        self.assertEqual(st["kv_bytes"], 4.0 * 32 * (r + dr))    # latent cache only: (r + dr) floats per position
        rt.close()

    def test_mla_wrong_weight_shape_refused_at_run(self):
        def b(p):
            o, q, c = p.reg("o", 4 * 6), p.reg("q", 4 * 8), p.reg("c", 16)
            p.in_reg, p.out_reg = q, o
            p.ins("MLA", (o, q, c), (0, 4 | 6 << 16, 8, p.weight("t.mla.w_uv") | p.weight("t.mla.w_uk") << 16))   # swapped
            p.ins("END")
        rt = vz_lib.Runtime(self.prog(b), self.model, max_t=8, max_seq=32)
        rt.set_input(1, np.zeros((1, 32), np.float32))
        rt.set_input(2, np.zeros((1, 16), np.float32))
        with self.assertRaises(RuntimeError):
            rt.run(T=1, pos=0)
        rt.close()

    def test_satt_program(self):
        # KV width must be the model's n_kv x head_dim (4 x 32 = 128)
        nh, nkv, hd, HI, dI, topk = 4, 4, 32, 2, 8, 5
        def b(p):
            o, q, k, v = p.reg("o", nh * hd), p.reg("q", nh * hd), p.reg("k", nkv * hd), p.reg("v", nkv * hd)
            qI, wI, kI = p.reg("qI", HI * dI), p.reg("wI", HI), p.reg("kI", dI)
            p.in_reg, p.out_reg = q, o
            p.ins("KVW", (vzx.NONE, k, v), (0,))
            p.ins("SATT", (o, q, qI, wI, kI), (0, nh | nkv << 16, hd | dI << 16, topk | HI << 16))
            p.ins("END")
        rt = vz_lib.Runtime(self.prog(b), self.model, max_t=16, max_seq=32)
        rng = np.random.default_rng(13)
        T = 12
        q, k, v = f32(T, nh * hd, rng=rng), f32(T, nkv * hd, rng=rng), f32(T, nkv * hd, rng=rng)
        qI, wI, kI = f32(T, HI * dI, rng=rng), np.abs(f32(T, HI, rng=rng)), f32(T, dI, rng=rng)
        got = []
        for a, bnd in ((0, 8), (8, 12)):
            for reg, arr in zip((1, 2, 3, 4, 5, 6), (q, k, v, qI, wI, kI)):
                rt.set_input(reg, np.ascontiguousarray(arr[a:bnd]))
            got.append(rt.run(T=bnd - a, pos=a, out_all=True))
        ref, _ = ref_dsa(nh, nkv, hd, HI, dI, q, k, v, qI, wI, kI, 0, T, topk)
        np.testing.assert_allclose(np.concatenate(got), ref, rtol=2e-4, atol=2e-5)
        rt.close()

    def test_satt_dense_limit_equals_att(self):
        """with top-k >= context, sparse attention is bit-identical to the dense ATT instruction"""
        nh, nkv, hd, HI, dI = 4, 4, 32, 2, 8
        def b(p):
            o, o2, q, k, v = p.reg("o", nh * hd), p.reg("o2", nh * hd), p.reg("q", nh * hd), p.reg("k", nkv * hd), p.reg("v", nkv * hd)
            qI, wI, kI = p.reg("qI", HI * dI), p.reg("wI", HI), p.reg("kI", dI)
            p.in_reg, p.out_reg = q, o
            p.ins("KVW", (vzx.NONE, k, v), (0,))
            p.ins("SATT", (o, q, qI, wI, kI), (0, nh | nkv << 16, hd | dI << 16, 64 | HI << 16))
            p.ins("ATT", (o2, q), (0, nh, nkv, hd))
            p.ins("END")
        rt = vz_lib.Runtime(self.prog(b), self.model, max_t=16, max_seq=32)
        rng = np.random.default_rng(14)
        T = 10
        for reg, arr in zip((2, 3, 4, 5, 6, 7), (f32(T, nh * hd, rng=rng), f32(T, nkv * hd, rng=rng), f32(T, nkv * hd, rng=rng),
                                                 f32(T, HI * dI, rng=rng), f32(T, HI, rng=rng), f32(T, dI, rng=rng))):
            rt.set_input(reg, arr)
        a = rt.run(T=T, pos=0, out_all=True)
        self.assertTrue(np.array_equal(a, rt.get(1)))
        rt.close()

    def test_sroute_feeds_dispatch(self):
        """sigmoid routing + DSP over the tiny model's experts + a shared expert (dense SwiGLU MLP, here built from
        expert 0's weights) added to the routed output; compared with a numpy MoE computed independently"""
        d, ff, E, K = 128, 64, 8, 2
        def b(p):
            x, lg = p.reg("x", d), p.reg("lg", E)
            ids, w = p.reg("ids", K, rows=vzx.ROWS_T, dtype=vzx.I32), p.reg("w", K)
            out, xe, ye = p.reg("out", d), p.reg("xe", d, rows=vzx.ROWS_N), p.reg("ye", d, rows=vzx.ROWS_N)
            ga, up = p.reg("ga", ff, rows=vzx.ROWS_N), p.reg("up", ff, rows=vzx.ROWS_N)
            sg, su, sh = p.reg("sg", ff), p.reg("su", ff), p.reg("sh", d)
            p.in_reg, p.out_reg = x, out
            p.ins("QMV", (lg, x), (p.weight("blk.0.router"),))
            p.ins("SROUTE", (ids, w, lg), (K, p.weight("t.router.bias"), 1.5, 1 | 1 << 8 | 1 << 16))
            es = p.expert_set("blk.0.exp.%d.", ["w_gate", "w_up", "w_down"], 0)
            dsp = p.ins("DSP", (out, x, ids, w, xe, ye), (es, 0, 4, 0))   # region start set below
            # shared expert: dense SwiGLU MLP on x, added to the routed output
            p.ins("QMV", (sg, x), (p.weight("blk.0.exp.0.w_gate"),))
            p.ins("QMV", (su, x), (p.weight("blk.0.exp.0.w_up"),))
            p.ins("MAP", (sg, sg, su), (vzx.MAP_FN["silu_mul"],))
            p.ins("QMV", (sh, sg), (p.weight("blk.0.exp.0.w_down"),))
            p.ins("MAP", (out, out, sh), (vzx.MAP_FN["add"],))
            p.ins("END")
            r0 = len(p.insts)
            p.ins("QMV", (ga, xe), (vzx.Program.expert_w(es, 0),))
            p.ins("QMV", (up, xe), (vzx.Program.expert_w(es, 1),))
            p.ins("MAP", (ga, ga, up), (vzx.MAP_FN["silu_mul"],))
            p.ins("QMV", (ye, ga), (vzx.Program.expert_w(es, 2),))
            op, fl, o, im = p.insts[dsp]
            p.insts[dsp] = (op, fl, o, [es, r0, 4, 0])
        rt = vz_lib.Runtime(self.prog(b, topk=K), self.model, max_t=8, max_seq=32)
        rng = np.random.default_rng(15)
        T = 6
        x = f32(T, d, rng=rng)
        rt.set_input(0, x)
        got = rt.run(T=T, pos=0, out_all=True)
        meta, ents = I.read_vzm(self.vzm)
        raw = open(self.vzm, "rb").read()
        def W(name):
            e = next(e for e in ents if e["name"] == name)
            return np.frombuffer(raw, "<f4", int(np.prod(e["shape"])), e["offset"]).reshape(e["shape"]).astype(np.float64)
        silu = lambda z: z / (1 + np.exp(-z))
        def mlp(xx, pre):
            return (silu(xx @ W(pre + "w_gate").T) * (xx @ W(pre + "w_up").T)) @ W(pre + "w_down").T
        lg = x.astype(np.float64) @ W("blk.0.router").T
        rid, rw = ref_sroute(lg.astype(np.float32), self.bias, K, 1, 1, True, 1.5)
        ref = np.zeros((T, d))
        for t in range(T):
            for j in range(K):
                ref[t] += rw[t, j] * mlp(x[t:t + 1].astype(np.float64), f"blk.0.exp.{rid[t, j]}.")[0]
        ref += mlp(x.astype(np.float64), "blk.0.exp.0.")
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)
        self.assertTrue(np.array_equal(rt.get(2), rid))
        rt.close()

    def test_malformed_v2_rejected(self):
        bad = [
            ("LATT", lambda p, r: (r[0], r[1], r[2], r[3]), (0, 3, 4 | 4 << 16, 0)),     # H x dk != cols
            ("LATT", lambda p, r: (r[0], r[1], r[2], r[3]), (0, 1, 4 | 4 << 16, 1)),     # delta rule without beta
            ("SATT", lambda p, r: (r[0], r[1], r[2], r[3], r[4]), (0, 1 | 1 << 16, 4 | 4 << 16, 0 | 1 << 16)),  # topk 0
            ("MLA", lambda p, r: (r[0], r[1], r[2]), (0, 1 | 4 << 16, 4, 999 | 999 << 16)),  # weight index
            ("SROUTE", lambda p, r: (r[0], r[1], r[2]), (1, 0xFFFFFFFF, 1.0, 3 | 1 << 8)),  # ids not i32
        ]
        for op, ops, imm in bad:
            def b(p, op=op, ops=ops, imm=imm):
                r = [p.reg(f"r{i}", 4) for i in range(6)]
                p.in_reg, p.out_reg = r[1], r[0]
                p.ins(op, ops(p, r), imm)
                p.ins("END")
                p.version = 2
            with self.assertRaises(RuntimeError, msg=op):
                vz_lib.Runtime(self.prog(b), self.model, max_t=8, max_seq=32)


if __name__ == "__main__":
    unittest.main(verbosity=2)
