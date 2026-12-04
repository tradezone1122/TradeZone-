"""A3: streaming parallel top-k in rtl/vz_moe.sv (PTOPK = 1), on the VZX-H v2 engine (rtl/vz_engine2.sv, SIMD VPU).

Gate (docs/FINAL_ROADMAP.md, unchanged): Kimi routing (E 896, k 16) <= 2 000 cycles with identical ids.
Checked here:
  - Kimi geometry (sigmoid + bias, renorm, routed scale): memory bit-exact vs the model (tools/vz_a5.py seq2_exec,
    whose selection is the original scan's order), ids equal to an independent float64 selection;
  - ties and special values (many equal keys, +/-0, NaN, -inf): ids and order identical to the scan model;
  - cycle split: total ROUTE cycles, VPU cycles, and the selection part (total - VPU).
A3 fused sigmoid (TestFusedSigmoidTopK: rtl/vz_engine2.sv MFS = 1, rtl/vz_moe.sv FSIG = 1): every case again on
that build against the model with the same option (tools/vz_vpu.py MOE_FSIG); the Kimi case also checks that the
weights and ids equal those of the unfused model, and the gate is asserted on the TOTAL ROUTE cycles.
HDL-SIM (Verilator): cycles, no clock frequency.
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

HAVE = A.have_verilator() if hasattr(A, "have_verilator") else True
REC = {}
TMP = tempfile.mkdtemp(prefix="topk_")


def f32(a):
    return np.asarray(a, np.float32).view(np.uint32)


class TestParallelTopK(unittest.TestCase):
    AW, L, DMAX = 13, 16, 256
    MFS, PFX = 0, ""

    @classmethod
    def setUpClass(cls):
        cls.exe = A.compile_engine2(cls.AW, cls.L, cls.DMAX, MFS=cls.MFS)
        cls.ext = os.path.join(TMP, "empty.bin")
        with open(cls.ext, "wb") as f:
            f.write(b"\0" * 64)
        cls.extb = A.read_bytes(cls.ext)

    def route(self, lg, bias, k, mode, scale=1.0, name=""):
        E = len(lg)
        mem = np.zeros(1 << self.AW, np.uint32)
        mem[0:E] = f32(lg)
        mem[1000:1000 + E] = f32(bias)
        mem[4000] = f32([scale])[0]
        sub = k | (64 if mode else 0)
        P = [A.h2_ins("ROUTE", sub=sub, ln=E, a=0, b=1000, d=1950, x0=1990, x1=2100, s=4000), A.h2_ins("END")]
        ref = mem.copy()
        m = A.seq2_exec(ref, P, self.extb, L=self.L, DMAX=self.DMAX, MFS=self.MFS)
        self.assertEqual(m["err"], "done")
        self.ref0 = mem.copy()                                   # unfused model, for the fused cross-check
        A.seq2_exec(self.ref0, P, self.extb, L=self.L, DMAX=self.DMAX)
        out, st, _, _ = A.run_tb_engine2(mem, P, self.ext, AW=self.AW, L=self.L, DMAX=self.DMAX, exe=self.exe)
        self.assertEqual(st["err"], 0, st)
        self.assertTrue(np.array_equal(out, ref), f"{name}: memory != model")
        ids = out[1990:1990 + k].tolist()
        sel_cycles = st["cycles"] - st["vpu_cycles"]
        name = self.PFX + name
        REC[name] = dict(E=E, k=k, mode=mode, cycles=st["cycles"], vpu_cycles=st["vpu_cycles"],
                         selection_and_overhead_cycles=sel_cycles, ids=ids)
        return ids, out, st

    def test_kimi_geometry(self):
        r = np.random.default_rng(9)
        E, k = 896, 16
        lg = r.standard_normal(E).astype(np.float32)
        bias = (0.05 * r.standard_normal(E)).astype(np.float32)
        ids, out, st = self.route(lg, bias, k, 1, 2.827, "kimi_E896_k16_sigmoid_bias")
        sg = 1 / (1 + np.exp(-lg.astype(np.float64)))
        sel = np.argsort(-(sg + bias), kind="stable")[:k]
        self.assertEqual(ids, sel.tolist())
        w = out[1950:1950 + k].view(np.float32).astype(np.float64)
        self.assertLess(np.abs(w - sg[sel] / sg[sel].sum() * 2.827).max(), 1e-6)
        # selection part: E + 1 streaming cycles + a fixed number of cycles per selected id (write value, write id)
        self.assertLessEqual(st["cycles"] - st["vpu_cycles"], 2000)
        # weights and ids identical to the unfused model (fused or not)
        self.assertTrue(np.array_equal(out[1950:1950 + k], self.ref0[1950:1950 + k]))
        self.assertTrue(np.array_equal(out[1990:1990 + k], self.ref0[1990:1990 + k]))
        if self.MFS:
            self.assertLessEqual(st["cycles"], 2000, "A3 gate on the total ROUTE cycles")
        REC[self.PFX + "gate"] = dict(gate="Kimi routing (E 896, k 16) <= 2000 cycles", total_route_cycles=st["cycles"],
                           selection_cycles=st["cycles"] - st["vpu_cycles"], vpu_cycles=st["vpu_cycles"],
                           met_for_selection=st["cycles"] - st["vpu_cycles"] <= 2000,
                           met_for_total=st["cycles"] <= 2000,
                           before_a3_engine_v1_scan_lower_bound=2 * E * k)

    def test_olmoe_geometry_softmax(self):
        r = np.random.default_rng(3)
        lg = r.standard_normal(64).astype(np.float32)
        ids, _, _ = self.route(lg, np.zeros(64, np.float32), 8, 0, 1.0, "olmoe_E64_k8_softmax")
        p = np.exp(lg.astype(np.float64) - lg.max())
        self.assertEqual(ids, np.argsort(-p, kind="stable")[:8].tolist())

    def test_ties_and_specials(self):
        """sigmoid saturates: many keys become exactly 1.0 or 0.0 -> massive ties; NaN / inf logits"""
        E, k = 300, 31
        lg = np.full(E, 40.0, np.float32)                          # sigmoid -> 1.0 exactly for all
        lg[::7] = -40.0
        lg[5], lg[200] = np.inf, -np.inf
        lg[250] = np.nan
        bias = np.zeros(E, np.float32)
        bias[100:110] = -0.0
        self.route(lg, bias, k, 1, 1.0, "ties_E300_k31")           # memory == scan model (ids and order)

    def test_k1_and_k_equals_e(self):
        r = np.random.default_rng(5)
        lg = r.standard_normal(32).astype(np.float32)
        self.route(lg, np.zeros(32, np.float32), 1, 0, 1.0, "E32_k1")
        self.route(lg[:20], np.zeros(20, np.float32), 20, 0, 1.0, "E20_k20")


class TestFusedSigmoidTopK(TestParallelTopK):
    MFS, PFX = 1, "fsig_"


def tearDownModule():
    if REC:
        os.makedirs(os.path.join(ROOT, "results", "a_items"), exist_ok=True)
        with open(os.path.join(ROOT, "results", "a_items", "topk_results.json"), "w") as f:
            json.dump(dict(label="HDL-SIM (Verilator, rtl/vz_engine2.sv + vz_moe PTOPK=1; fsig_*: MFS=1); cycles, "
                                 "no frequency",
                           results=REC), f, indent=1)


if __name__ == "__main__":
    unittest.main()
