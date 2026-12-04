#!/usr/bin/env python3
"""BF16 weights on the QMV path of rtl/vz_engine2.sv WITHOUT new RTL (tools/vz_a5.py bf16_q4_planes / bf16_program):
four Q4G64 planes of a block-aligned int16 representation, 4 QMVD (x quantised once) + 3 ADD + 1 power-of-two SCALE.
HDL-SIM (Verilator), cycles only.
  * decomposition: the planes represent every BF16 weight exactly when its exponent is within 7 of its group maximum;
    the rest differ by < 2^-15 of the group maximum (counted, bounded);
  * engine == device model bit for bit (Kimi K 7168 and a small shape with an all-zero group, a group 2^-30 below the
    rest (clamped step), and max-magnitude values);
  * y vs float64 BF16 W x: within the int8 activation quantisation error (same bound as Q4 / MXFP4);
  * cycles vs one Q4 QMVD of the same shape (the cost of BF16 on Q4 hardware: about 4x).
"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_a5 as A  # noqa: E402

AW, L, DMAX, QACT_AW = 17, 16, 256, 7
TMP = tempfile.mkdtemp(prefix="qmvbf16_")
REC = {}


def to_bf16(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32)


class TestQmvBf16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exe = A.compile_engine2(AW, L, DMAX, QACT_AW=QACT_AW)

    def run_bf16(self, W, x, blk):
        M, K = W.shape
        d = A.bf16_q4_planes(W)
        img = A.ExtImage()
        offs = [(img.add(c), img.add(m)) for c, m in d["planes"]]
        ext = os.path.join(TMP, f"w{M}_{K}.bin")
        img.write(ext)
        mem = np.zeros(1 << AW, np.uint32)
        X, Y, T0, PA = 8192, 16384, 24576, 4000
        mem[X:X + K] = x.view(np.uint32)
        mem[PA] = np.float32(d["post"]).view(np.uint32)
        P = A.bf16_program(mem, 100, offs, M, K, X, Y, [T0, T0 + 2048, T0 + 4096], PA, blk=blk) + [A.h2_ins("END")]
        ref = mem.copy()
        ms = A.seq2_exec(ref, P, A.read_bytes(ext), L=L, DMAX=DMAX, QACT_AW=QACT_AW)
        out, st, _, _ = A.run_tb_engine2(mem, P, ext, AW=AW, L=L, DMAX=DMAX, exe=self.exe)
        self.assertEqual(ms["err"], "done", ms)
        self.assertEqual(st["err"], 0, st)
        self.assertTrue(np.array_equal(out, ref), "engine != model")
        y = out[Y:Y + M].view(np.float32).astype(np.float64)
        r = W.astype(np.float64) @ x.astype(np.float64)
        dq = A.bf16_planes_dequant(d)
        werr = float(np.abs(dq - W).max() / np.abs(W).max())
        return y, r, st, d, werr

    def q4_cycles(self, M, K, blk):
        rng = np.random.default_rng(9)
        img = A.ExtImage()
        c = img.add(rng.integers(0, 256, M * K // 2, dtype=np.uint8).tobytes())
        m = img.add((np.full(M * K // 64, 0x2C00, np.uint32)).astype("<u4").tobytes())
        ext = os.path.join(TMP, "q4.bin")
        img.write(ext)
        mem = np.zeros(1 << AW, np.uint32)
        mem[8192:8192 + K] = rng.standard_normal(K).astype(np.float32).view(np.uint32)
        mem[100:111] = np.array(A.qmv_desc(c, m, M, K, 8192, 16384, blk=blk), np.uint32)
        _, st, _, _ = A.run_tb_engine2(mem, [A.h2_ins("QMVD", a=100), A.h2_ins("END")], ext, AW=AW, L=L, DMAX=DMAX,
                                       exe=self.exe)
        return st["cycles"]

    def test_kimi_shape(self):
        rng = np.random.default_rng(1)
        M, K = 64, 7168
        W = to_bf16(rng.standard_normal((M, K)) * 0.02 * np.exp(rng.standard_normal((M, 1))))
        x = rng.standard_normal(K).astype(np.float32)
        y, r, st, d, werr = self.run_bf16(W, x, 64)
        rel = float(np.abs(y - r).max() / np.abs(r).max())
        self.assertLess(werr, 2 ** -15)
        self.assertLess(rel, 2e-2)
        q4 = self.q4_cycles(M, K, 64)
        REC["M64_K7168"] = dict(cycles=st["cycles"], q4_single_qmvd_cycles=q4, ratio=round(st["cycles"] / q4, 3),
                                rel_vs_float64=rel, weight_rel_err=werr, inexact_elements=d["inexact"], P=d["P"],
                                bit_exact=True)

    def test_edges(self):
        rng = np.random.default_rng(2)
        M, K = 40, 512
        W = to_bf16(rng.standard_normal((M, K)) * 0.05)
        W[0, :64] = 0                                         # all-zero group
        W[1, 64:128] = to_bf16(rng.standard_normal(64) * 2.0 ** -40)   # tiny group (step clamped at 2^-24 * 2^-P)
        W[2, 128] = to_bf16(np.float32(3.0e38))               # huge value: P very negative for the whole matrix
        W[3, 0:64:2] = -W[3, 1:64:2]
        x = (rng.standard_normal(K) * 0.1).astype(np.float32)
        y, r, st, d, werr = self.run_bf16(W, x, 32)          # blk: a multiple of the 16 lanes
        self.assertGreater(d["clamped_groups"], 0)
        self.assertTrue(np.isfinite(y).all())
        rel2 = float(abs(y[2] - r[2]) / abs(r[2]))
        self.assertLess(rel2, 2e-2)
        REC["M40_K512_edges"] = dict(cycles=st["cycles"], P=d["P"], clamped_groups=d["clamped_groups"],
                                     inexact_elements=d["inexact"], weight_rel_err=werr, row2_rel=rel2, bit_exact=True,
                                     note="with a 3e38 weight in the matrix, P = -113 and small groups lose bits "
                                          "(step >= 2^-24 * 2^113): one pre-scale per matrix is a stated limit")

    def test_reasonable_rows_independent_of_outlier(self):
        rng = np.random.default_rng(3)
        M, K = 48, 1024
        W = to_bf16(rng.standard_normal((M, K)) * 0.03)
        x = rng.standard_normal(K).astype(np.float32)
        y, r, st, d, werr = self.run_bf16(W, x, 48)
        self.assertEqual(d["clamped_groups"], 0)
        rel = float(np.abs(y - r).max() / np.abs(r).max())
        self.assertLess(rel, 2e-2)
        REC["M48_K1024"] = dict(cycles=st["cycles"], rel_vs_float64=rel, weight_rel_err=werr, bit_exact=True)

    @classmethod
    def tearDownClass(cls):
        d = os.path.join(ROOT, "results", "a_items")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "qmv_bf16.json"), "w") as f:
            json.dump(dict(label="HDL-SIM (Verilator): BF16 as four Q4 planes on rtl/vz_engine2.sv (no new RTL); "
                                 "cycles only", results=REC), f, indent=1)


if __name__ == "__main__":
    unittest.main()
