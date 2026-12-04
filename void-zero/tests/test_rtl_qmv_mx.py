#!/usr/bin/env python3
"""MXFP4 in the QMV path of rtl/vz_engine2.sv (Kimi K3.1 experts; rtl/vz_tile.sv MXF / OP_QMVX, rtl/vz_epi_lane.sv mx,
rtl/vz_mx_lane.sv) — HDL-SIM (Verilator), cycles only.

  * model: the device image of a checkpoint-layout MXFP4 matrix dequantises to the same weights as an independent
    float64 decode; the model's y vs float64 W x is within the int8 activation-quantisation error;
  * engine QMX = 1: QMVD with flags bit 1 on random MXFP4 weights (Kimi geometry K 3584 and small shapes, partial row
    blocks, every E8M0 edge: 0, 1, 2, 127, 254) — engine memory == device model bit for bit; with reuse (bit 0) too;
  * the same QMX = 1 build still runs Q4G64 QMVD bit-exactly (no regression of the existing format);
  * a default (QMX = 0) build rejects flags bit 1 with QMV error 1 (engine error 13), as the model does.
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

AW, L, DMAX, QACT_AW = 17, 16, 256, 6
TMP = tempfile.mkdtemp(prefix="qmvmx_")
REC = {}


def rand_mx(rng, M, K, edge=False):
    packed = rng.integers(0, 256, (M, K // 2), dtype=np.uint8)
    sc = rng.integers(118, 128, (M, K // 32)).astype(np.uint8)       # typical weight scales 2^-9 .. 2^0
    if edge:
        flat = sc.reshape(-1)
        flat[:5] = [0, 1, 2, 127, 254]
        flat[5:5 + 8] = rng.choice([0, 1, 2, 127, 140, 200, 254], 8)
    return packed, sc


class TestQmvMx(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exe = A.compile_engine2(AW, L, DMAX, QACT_AW=QACT_AW, QMX=1)

    def run_qmv(self, ext_parts, descs, xs, exe=None, qmx=1):
        img = A.ExtImage()
        offs = [img.add(b) for b in ext_parts]
        ext = os.path.join(TMP, f"e{len(REC)}_{np.random.randint(1 << 30)}.bin")
        img.write(ext)
        extb = A.read_bytes(ext)
        mem = np.zeros(1 << AW, np.uint32)
        P = []
        for i, (d, x) in enumerate(zip(descs, xs)):
            d = d(offs)
            if x is not None:
                mem[d[4]:d[4] + len(x)] = np.asarray(x, np.float32).view(np.uint32)
            mem[100 + 12 * i:111 + 12 * i] = np.array(d, np.uint32)
            P.append(A.h2_ins("QMVD", a=100 + 12 * i))
        P.append(A.h2_ins("END"))
        ref = mem.copy()
        ms = A.seq2_exec(ref, P, extb, L=L, DMAX=DMAX, QACT_AW=QACT_AW, QMX=qmx)
        out, st, _, _ = A.run_tb_engine2(mem, P, ext, AW=AW, L=L, DMAX=DMAX, exe=exe or self.exe)
        return out, ref, st, ms

    def test_model_vs_float64(self):
        rng = np.random.default_rng(1)
        M, K = 48, 3584
        packed, sc = rand_mx(rng, M, K)
        c, m = A.mx_device_image(packed, sc)
        codes, e0, e1 = A.mx_from_ext(c + m, 0, len(c), M, K)
        W = A.mx_dequant(packed, sc)
        dev = (A.E2M1_X2[codes] * 0.5).reshape(M, K // 64, 64)
        s0 = np.repeat(2.0 ** (e0 - 127.0), 32, axis=1).reshape(M, K // 64, 32)
        s1 = np.repeat(2.0 ** (e1 - 127.0), 32, axis=1).reshape(M, K // 64, 32)
        dev = np.concatenate([dev[:, :, :32] * s0, dev[:, :, 32:] * s1], 2).reshape(M, K)
        self.assertTrue(np.array_equal(dev, W), "device image != checkpoint dequantisation")
        x = rng.standard_normal(K).astype(np.float32)
        y = A.mx_model(codes, e0, e1, x).astype(np.float64)
        r = W @ x.astype(np.float64)
        rel = float(np.abs(y - r).max() / np.abs(r).max())
        REC["model_rel_vs_float64_int8_act"] = rel
        self.assertLess(rel, 2e-2)

    def test_engine_mx_bitexact(self):
        rng = np.random.default_rng(2)
        cases = [(256, 3584, 128, True), (40, 128, 32, True), (3, 64, 16, False), (200, 1024, 64, True)]
        for M, K, blk, edge in cases:
            packed, sc = rand_mx(rng, M, K, edge)
            c, m = A.mx_device_image(packed, sc)
            x = (rng.standard_normal(K) * rng.choice([1e-3, 1.0, 30.0])).astype(np.float32)
            desc = lambda o, M=M, K=K, blk=blk: A.qmv_desc(o[0], o[1], M, K, 4096, 16384, reuse=2, blk=blk)
            out, ref, st, ms = self.run_qmv([c, m], [desc], [x])
            self.assertEqual(ms["err"], "done", ms)
            self.assertEqual(st["err"], 0, st)
            self.assertTrue(np.array_equal(out, ref), f"engine != model for {(M, K, blk)}")
            y = out[16384:16384 + M].view(np.float32)
            if not edge:                                   # edge scales (E8M0 254 = 2^127) may overflow on purpose
                self.assertTrue(np.isfinite(y).all())
            REC[f"mx_M{M}_K{K}_blk{blk}"] = dict(cycles=st["cycles"], bit_exact=True, edge_scales=edge,
                                                 non_finite_rows=int((~np.isfinite(y)).sum()))

    def test_engine_mx_reuse_and_q4_same_build(self):
        rng = np.random.default_rng(3)
        M, K = 64, 512
        packed, sc = rand_mx(rng, M, K)
        c, m = A.mx_device_image(packed, sc)
        G = K // 64
        q4c = rng.integers(0, 256, (M, G, 32), dtype=np.uint8).tobytes()
        q4m = (np.float16(0.01) * np.ones((M, G), np.float16)).view(np.uint16).astype(np.uint32)
        q4m = (q4m | (np.float16(-0.05) * np.ones((M, G), np.float16)).view(np.uint16).astype(np.uint32) << 16)
        x = rng.standard_normal(K).astype(np.float32)
        descs = [lambda o: A.qmv_desc(o[0], o[1], M, K, 4096, 16384, reuse=2, blk=64),           # MX
                 lambda o: A.qmv_desc(o[0], o[1], M, K, 4096, 20000, reuse=3, blk=64),           # MX, reuse x
                 lambda o: A.qmv_desc(o[2], o[3], M, K, 4096, 24000, reuse=1, blk=64),           # Q4, reuse x
                 lambda o: A.qmv_desc(o[2], o[3], M, K, 4096, 28000, reuse=0, blk=64)]           # Q4
        out, ref, st, ms = self.run_qmv([c, m, q4c, q4m.astype("<u4").tobytes()], descs, [x, None, None, None])
        self.assertEqual(ms["err"], "done", ms)
        self.assertEqual(st["err"], 0, st)
        self.assertTrue(np.array_equal(out, ref))
        self.assertTrue(np.array_equal(out[16384:16384 + M], out[20000:20000 + M]))     # reuse gives the same y
        self.assertTrue(np.array_equal(out[24000:24000 + M], out[28000:28000 + M]))
        REC["mx_reuse_and_q4_same_build"] = dict(cycles=st["cycles"], bit_exact=True)

    def test_default_build_rejects_mx(self):
        rng = np.random.default_rng(4)
        exe0 = A.compile_engine2(AW, L, DMAX, QACT_AW=QACT_AW)
        packed, sc = rand_mx(rng, 16, 64)
        c, m = A.mx_device_image(packed, sc)
        desc = lambda o: A.qmv_desc(o[0], o[1], 16, 64, 4096, 16384, reuse=2, blk=16)
        out, ref, st, ms = self.run_qmv([c, m], [desc], [np.ones(64, np.float32)], exe=exe0, qmx=0)
        self.assertEqual((ms["err"], ms["qmv_err"]), (13, 1))
        self.assertEqual(st["err"], 13, st)
        self.assertTrue(np.array_equal(out, ref))
        REC["default_build_rejects_mx"] = dict(engine_err=st["err"])

    @classmethod
    def tearDownClass(cls):
        d = os.path.join(ROOT, "results", "a_items")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "qmv_mx.json"), "w") as f:
            json.dump(dict(label="HDL-SIM (Verilator): MXFP4 QMVD on rtl/vz_engine2.sv QMX = 1; cycles only", results=REC),
                      f, indent=1)


if __name__ == "__main__":
    unittest.main()
