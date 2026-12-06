#!/usr/bin/env python3
"""A10: TANH as ONE VPU microprogram (op 21, tools/vz_vpu.py m_tanh -> rtl/vz_vpu_ucode.svh; rtl/vz_vpu_simd.sv).

  * model accuracy vs float64 at every input scale 1e-30 .. 50 (the composed 2 sigma(2x) - 1 loses everything near 0);
  * HDL-SIM, SIMD VPU (L = 16, with and without stall): TANH commands on random data and on the REAL Kimi layer-0
    SiTU inputs (g / beta, u / lbeta) — memory == model bit for bit, cycles == model;
  * HDL-SIM, engine2 (Verilator): the real layer-0 dense SiTU (270,336 elements) with the TANH op, memory bit-exact
    vs the device model; accuracy vs float64 (was 8.1e-6 with the composed tanh).
Results: results/kimi_k31/situ_tanh_hdl.json.  Labels: HDL-SIM; float64 references are independent (numpy).
"""
import json
import os
import shutil
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_simd as S  # noqa: E402
import vz_vpu as V  # noqa: E402

CAP = os.path.join(ROOT, "results", "kimi_k31", "capture_paris.npz")
REC = {}
OP = V.VOP["TANH"]


def model_tanh(x):
    r = np.zeros((16, x.size), np.uint32)
    r[0] = np.asarray(x, np.float32).view(np.uint32)
    V.run_ucode(V.PROGS[OP][1], r)
    return r[3].view(np.float32)


class TestTanhModel(unittest.TestCase):
    def test_accuracy_all_scales(self):
        rng = np.random.default_rng(1)
        worst = {}
        for s in (1e-30, 1e-8, 1e-3, 0.05, 0.5, 2, 10, 50):
            x = rng.normal(0, s, 20000).astype(np.float32)
            ref = np.tanh(x.astype(np.float64))
            worst[s] = float(np.max(np.abs(model_tanh(x) - ref) / np.abs(ref)))
            self.assertLess(worst[s], 3e-7, s)
        x = np.array([0.0, -0.0, 44.0, -44.0, 100.0, -100.0, 3e38, -3e38], np.float32)
        y = model_tanh(x)
        self.assertEqual(list(y.view(np.uint32)[:2]), [0, 0x80000000])          # signed zero kept
        self.assertTrue(np.all(np.abs(y[2:] - np.sign(x[2:])) <= 1.2e-7))          # saturates to +-1 within 1 ulp
        REC["model_max_rel_vs_float64_per_sigma"] = {str(k): v for k, v in worst.items()}


@unittest.skipUnless(shutil.which("iverilog"), "iverilog missing")
class TestTanhSimdHdl(unittest.TestCase):
    def run_case(self, stall):
        rng = np.random.default_rng(3)
        mem = rng.normal(0, 1, 4096).astype(np.float32).view(np.uint32)
        if os.path.exists(CAP):
            z = np.load(CAP)
            b, lb = (float(v) for v in z["situ.beta"])
            mem[0:1500] = (z["situ.g"].reshape(-1)[:1500] / np.float32(b)).astype(np.float32).view(np.uint32)
            mem[1500:3000] = (z["situ.u"].reshape(-1)[:1500] / np.float32(lb)).astype(np.float32).view(np.uint32)
        cmds = [(OP, 700, 0, 0, 3000, 0, 0, 0), (OP, 333, 1500, 0, 3700, 0, 0, 0), (OP, 61, 4001, 0, 3, 0, 0, 0),
                (OP, 1, 1499, 0, 4090, 0, 0, 0)]
        ref = mem.copy()
        exp = []
        for c in cmds:
            S.simd_exec(ref, *c[:6], 16, c[6], c[7])
            exp.append((0, S.simd_cycles(c[0], c[1], 16, c[6])))
        out, res, _ = S.run_tb_simd(mem, cmds, L=16, stall_pct=stall, seed=5)
        self.assertEqual(res, exp, "error codes / cycles")
        self.assertTrue(np.array_equal(out[:4092], ref[:4092]), "memory != model")   # last 4 words: testbench
        x = mem[0:700].view(np.float32).astype(np.float64)
        e = float(np.max(np.abs(out[3000:3700].view(np.float32) - np.tanh(x)) / np.maximum(np.abs(np.tanh(x)), 1e-30)))
        REC[f"simd_L16_stall{stall}"] = dict(commands=len(cmds), bit_exact=True, cycles=[c for _, c in res],
                                            real_situ_inputs=os.path.exists(CAP), max_rel_vs_float64=e)
        self.assertLess(e, 3e-7)

    def test_simd(self):
        self.run_case(0)

    def test_simd_stall(self):
        self.run_case(25)


@unittest.skipUnless(shutil.which("verilator") and os.path.exists(CAP), "verilator or capture missing")
class TestSituEngine2(unittest.TestCase):
    def test_real_layer0_situ_with_tanh_op(self):
        import vz_kimi_hdl_layer as H
        z = np.load(CAP)
        R = H.Runner()
        r = H.st_situ(R, z, tanh_op=True)
        self.assertTrue(r["memory_bit_exact_vs_model"])
        self.assertLess(r["rel_vs_float64"], 1e-6)
        REC["engine2_situ_layer0_tanh_op"] = r


def tearDownModule():
    if REC:
        p = os.path.join(ROOT, "results", "kimi_k31", "situ_tanh_hdl.json")
        old = json.load(open(p)) if os.path.exists(p) else {}
        old.update(REC)
        old["label"] = ("HDL-SIM (Icarus SIMD VPU, Verilator engine2) + model; A10 TANH op 21; float64 = numpy; the "
                        "composed form on the same engine2 SiTU data measured 8.1e-6 (capture_paris_hdl_layer.json)")
        json.dump(old, open(p, "w"), indent=1)


if __name__ == "__main__":
    unittest.main()
