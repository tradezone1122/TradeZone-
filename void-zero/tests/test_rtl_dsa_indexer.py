#!/usr/bin/env python3
"""A6: the Kimi DSA indexer over n > index_topk positions ON THE ENGINE (rtl/vz_engine2.sv, HDL-SIM, Verilator).

Indexer (src/vz_ops2.c vz_dsa_select): score_j = sum_h w_h relu(q_h . k_j), then the index_topk = 2048 largest of the
n cached positions, ascending, lowest index first on ties. Engine program (no host step between):
  * per head h: VPUD MV   D_h[j] = q_h . k_j            (rows = n, stride = dI; the K cache as stored, [n][dI])
  * per head h: VPUD RELU D_h = max(D_h, +0)             (op 22, A6)
  * VPUD VM (DMAX-wide chunks): score = sum_h w_h D_h
  * TOPKD (op 10, rtl/vz_topk_radix.sv): exact radix select -> 2048 ascending indices + count.
Shapes: Kimi K3.1 Pro indexer (32 heads, head dim 128, index_topk 2048), n = 4096 cached positions. Inputs: SYNTHETIC
(seeded normal q, k, w) - the real-weights runs never reached > 2048 positions (CPU prefill of 4096 tokens is out of
reach here); the shapes, op sequence and selection rule are the real ones.
Checks: engine memory == device model (tools/vz_a5.py seq2_exec, incl. topk_exec) bit for bit; scores vs float64 (rel);
selection == the radix model on the engine's scores == the C selection rule on the same scores (vz_dsa_select via
ctypes on positive scores) ; overlap with the C runtime's own selection (own fp32 summation order) and with float64;
TOPKD alone on tie-heavy scores and its three error paths (k = 0, NaN -> 10; range -> 15) on RTL and model.
Labels: HDL-SIM cycles (testbench memories, latency 0; no frequency).
"""
import ctypes as C
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_a5 as A  # noqa: E402

HI, DI, TOPK, NPOS = 32, 128, 2048, 4096
AW, L, DMAX, IAW = 20, 16, 2048, 7
REC = {}
ONE = 0x3000                                # address of the MV scale 1.0 (the S operand is an address)


def clib():
    try:
        import vz_lib
        lib = vz_lib.lib()
        fp, ip = C.POINTER(C.c_float), C.POINTER(C.c_int32)
        lib.vz_dsa_select.argtypes = [C.c_int, C.c_int, fp, fp, fp, C.c_int, C.c_int, C.c_int, ip, ip]
        return lib
    except Exception:
        return None


def c_select(lib, qI, wI, kI, k):
    """the C runtime's selection for one token at position n - 1 (sees positions 0..n-1)"""
    n = kI.shape[0]
    P = lambda a: a.ctypes.data_as(C.POINTER(C.c_float if a.dtype == np.float32 else C.c_int32))  # noqa: E731
    sel, nsel = np.empty(k, np.int32), np.empty(1, np.int32)
    q, w, kk = (np.ascontiguousarray(v, np.float32) for v in (qI, wI, kI))
    assert lib.vz_dsa_select(qI.shape[0], qI.shape[1], P(q), P(w), P(kk), n - 1, 1, k, P(sel), P(nsel)) == 0
    return sel[:nsel[0]]


def ext_file(tmp):
    p = os.path.join(tmp, "ext.bin")
    open(p, "wb").write(bytes(64))
    return p


@unittest.skipUnless(shutil.which("verilator"), "verilator missing")
class TestDsaIndexer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="dsa_")
        cls.ext = ext_file(cls.tmp)
        cls.exe = A.compile_engine2(AW, L, DMAX, IAW=IAW)
        cls.lib = clib()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(getattr(cls, "tmp", ""), True)
        if REC:
            json.dump(dict(label="HDL-SIM (Verilator) rtl/vz_engine2.sv: Kimi DSA indexer (MV + RELU + VM on the VPU, "
                                 "TOPKD rtl/vz_topk_radix.sv) over n > index_topk; SYNTHETIC inputs with the Kimi K3.1 "
                                 "indexer shapes; cycles only, testbench memories latency 0", results=REC),
                      open(os.path.join(ROOT, "results", "kimi_k31", "dsa_indexer_hdl.json"), "w"), indent=1)

    def run_both(self, mem, prog):
        ref = mem.copy()
        ms = A.seq2_exec(ref, prog, b"\0" * 64, L=L, DMAX=DMAX)
        out, st, _, so = A.run_tb_engine2(mem, prog, self.ext, AW=AW, L=L, DMAX=DMAX, exe=self.exe)
        return ref, ms, out, st, so

    def test_indexer_4096_positions(self):
        rng = np.random.default_rng(2026)
        qI = rng.standard_normal((HI, DI)).astype(np.float32)
        kI = rng.standard_normal((NPOS, DI)).astype(np.float32)
        wI = (rng.standard_normal(HI) * (DI ** -0.5 * HI ** -0.5)).astype(np.float32)
        Q, W, K, D, SC, SEL, CNT, DS, KD = 0x1000, 0x2000, 0x10000, 0x90000, 0xB0000, 0xB1000, 0xB2000, 0x100, 0x800
        mem = np.zeros(1 << AW, np.uint32)
        mem[Q:Q + HI * DI] = qI.reshape(-1).view(np.uint32)
        mem[W:W + HI] = wI.view(np.uint32)
        mem[ONE] = np.float32(1.0).view(np.uint32)
        mem[K:K + NPOS * DI] = kI.reshape(-1).view(np.uint32)
        prog, a = [], DS
        for h in range(HI):
            mem[a:a + 8] = [16, DI, Q + h * DI, K, D + h * NPOS, ONE, NPOS, DI]         # MV
            prog.append(A.h2_ins("VPUD", a=a))
            a += 8
            mem[a:a + 8] = [22, NPOS, D + h * NPOS, 0, D + h * NPOS, 0, 0, 0]           # RELU
            prog.append(A.h2_ins("VPUD", a=a))
            a += 8
        for c in range(0, NPOS, DMAX):
            mem[a:a + 8] = [17, DMAX, W, D + c, SC + c, 0, HI, NPOS]                     # VM
            prog.append(A.h2_ins("VPUD", a=a))
            a += 8
        assert a <= KD
        mem[KD:KD + 5] = [SC, NPOS, TOPK, SEL, CNT]
        prog += [A.h2_ins("TOPKD", a=KD), A.h2_ins("END")]
        ref, ms, out, st, so = self.run_both(mem, prog)
        self.assertEqual(ms["err"], "done", ms)
        self.assertEqual(st["err"], 0, so[-1500:])
        self.assertTrue(np.array_equal(out, ref), "engine memory != device model")
        sc = out[SC:SC + NPOS].view(np.float32).astype(np.float64)
        q64, k64, w64 = qI.astype(np.float64), kI.astype(np.float64), wI.astype(np.float64)
        r64 = (np.maximum(k64 @ q64.T, 0.0) * w64).sum(1)
        rel = float(np.abs(sc - r64).max() / np.abs(r64).max())
        self.assertLess(rel, 1e-5)
        sel = out[SEL:SEL + TOPK].astype(np.int64)
        self.assertEqual(int(out[CNT]), TOPK)
        self.assertTrue(np.all(np.diff(sel) > 0))
        model_sel, _, _ = A.topk_select(out[SC:SC + NPOS], TOPK)
        self.assertTrue(np.array_equal(sel, model_sel.astype(np.int64)))
        sel64 = np.sort(np.argsort(-r64, kind="stable")[:TOPK])
        row = dict(n=NPOS, heads=HI, head_dim=DI, topk=TOPK, cycles=st["cycles"], bit_exact_vs_model=True,
                   scores_rel_vs_float64=rel, count=int(out[CNT]),
                   overlap_vs_float64_selection=int(np.intersect1d(sel, sel64).size))
        if self.lib is not None:
            csel = c_select(self.lib, qI, wI, kI, TOPK)
            row["overlap_vs_c_runtime_selection"] = int(np.intersect1d(sel, csel).size)
            pos = out[SC:SC + NPOS].view(np.float32) - np.float32(sc.min()) + np.float32(1.0)     # > 0: relu = id
            if np.all(pos > 0):
                c2 = c_select(self.lib, np.ones((1, 1), np.float32), np.ones(1, np.float32), pos.reshape(-1, 1), TOPK)
                m2, _, _ = A.topk_select(pos.view(np.uint32), TOPK)
                self.assertTrue(np.array_equal(c2, m2.astype(np.int32)), "radix select != C selection rule")
                row["radix_rule_equals_c_rule_on_same_scores"] = True
        REC["indexer_n4096"] = row

    def test_topkd_ties_and_errors(self):
        rng = np.random.default_rng(7)
        S, SEL, CNT, KD = 0x4000, 0x6000, 0x7000, 0x100
        rows = {}
        for name, n, k, vals in (("ties", 3000, 1000, rng.choice(np.float32([-1, -0.0, 0.0, 0.5, 1, 1, 2]), 3000)),
                                 ("k_ge_n", 300, 300, rng.standard_normal(300).astype(np.float32)),
                                 ("inf", 500, 37, np.concatenate([np.float32([np.inf, -np.inf] * 10),
                                                                  rng.standard_normal(480).astype(np.float32)]))):
            mem = np.zeros(1 << AW, np.uint32)
            mem[S:S + n] = np.asarray(vals, np.float32).view(np.uint32)
            mem[KD:KD + 5] = [S, n, k, SEL, CNT]
            ref, ms, out, st, so = self.run_both(mem, [A.h2_ins("TOPKD", a=KD), A.h2_ins("END")])
            self.assertEqual((ms["err"], st["err"]), ("done", 0), (name, so[-800:]))
            self.assertTrue(np.array_equal(out, ref), name)
            m, _, _ = A.topk_select(mem[S:S + n], k)
            self.assertTrue(np.array_equal(out[SEL:SEL + len(m)], m), name)
            self.assertEqual(int(out[CNT]), min(n, k))
            rows[name] = dict(n=n, k=k, cycles=st["cycles"])
        for name, d, code in (("k0", [S, 100, 0, SEL, CNT], 10), ("range", [S, 100, 10, (1 << AW) - 5, CNT], 15),
                              ("nan", [S, 100, 10, SEL, CNT], 10)):
            mem = np.zeros(1 << AW, np.uint32)
            mem[S:S + 100] = rng.standard_normal(100).astype(np.float32).view(np.uint32)
            if name == "nan":
                mem[S + 50] = 0x7FC00000
            mem[KD:KD + 5] = d
            ref, ms, out, st, so = self.run_both(mem, [A.h2_ins("TOPKD", a=KD), A.h2_ins("END")])
            self.assertEqual(ms["err"], code, name)
            self.assertEqual(st["err"], code, (name, so[-800:]))
            rows["err_" + name] = dict(code=code)
        REC["topkd"] = rows


if __name__ == "__main__":
    unittest.main()
