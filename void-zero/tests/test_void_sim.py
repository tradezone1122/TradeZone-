#!/usr/bin/env python3
"""Phase 11: execution trace + cycle-aware simulator + backend registry.
Checks: tracing does not change results; the trace describes the executed program (counts, weight bytes); the
simulator is deterministic and responds to the resources it models in the right direction; the FPGA backend is
declared but refuses honestly (no device).

    python3 tests/test_void_sim.py
"""
import dataclasses
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tools", "void_sim"))
import vz_lib  # noqa: E402
from sim import PRESETS, Sim  # noqa: E402
from voidc.voidc import compile_source  # noqa: E402

QWEN = "/home/user/models/vzm/qwen2.5-0.5b-q4.vzm"
OLMOE = "/home/user/models/vzm/olmoe-1b-7b-q4.vzm"


@unittest.skipUnless(os.path.exists(QWEN) and os.path.exists(OLMOE), "models not available")
class TestVoidSim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="voidsim_")
        cls.q = os.path.join(cls.tmp, "q.vzx")
        compile_source(open(os.path.join(ROOT, "lang", "qwen2.void")).read(), cls.q, model_override=QWEN)
        cls.o = os.path.join(cls.tmp, "o.vzx")
        compile_source(open(os.path.join(ROOT, "lang", "olmoe.void")).read(), cls.o, entry="olmoe")
        cls.ids = np.load("/home/user/models/data/qwen_eval.npy")[:40].tolist()

    def trace_run(self, vzx, vzm, toks, decode=4):
        m = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=64)
        self.addCleanup(m.close)
        rt = vz_lib.Runtime(vzx, m, max_t=64, max_seq=64)
        self.addCleanup(rt.close)
        rt.trace_enable(200000)
        out = [rt.run(toks[:16], pos=0)[0]] + [rt.run([t], pos=16 + i)[0] for i, t in enumerate(toks[16:16 + decode])]
        ref = [m.forward(toks[:16], 0)] + [m.forward([t], 16 + i) for i, t in enumerate(toks[16:16 + decode])]
        return out, ref, rt.trace_read(), m.h

    def test_trace_does_not_change_results(self):
        out, ref, tr, h = self.trace_run(self.q, QWEN, self.ids)
        for a, b in zip(out, ref):
            self.assertTrue(np.array_equal(a, b))

    def test_trace_describes_the_program(self):
        _, _, tr, h = self.trace_run(self.q, QWEN, self.ids, decode=1)
        ops = vz_lib.Runtime.OPS
        last = tr[tr["pc"] == tr["pc"].max()]
        self.assertEqual(ops[int(last["op"][0])], "QMV")             # LM head last
        dec = tr[tr["seq"] >= np.where((tr["rows"] == 1) & (tr["pc"] == 0))[0][0]]
        qmv = dec[dec["op"] == ops.index("QMV")]
        self.assertEqual(len(qmv), 7 * h.n_layers + 1)              # q,k,v,o,gate,up,down per layer + head
        self.assertEqual(int((dec["op"] == ops.index("ATT")).sum()), h.n_layers)
        self.assertGreater(int(qmv["w_bytes"].sum()), 200e6)

    def test_moe_trace_has_regions(self):
        ids = np.load("/home/user/models/data/olmoe_code_eval.npy")[:24].tolist()
        _, _, tr, h = self.trace_run(self.o, OLMOE, ids, decode=1)
        dec = tr[tr["seq"] >= np.where((tr["rows"] == 1) & (tr["pc"] == 0))[0][0]]
        region = dec[dec["flags"] == 1]
        self.assertEqual(int((dec["op"] == vz_lib.Runtime.OPS.index("DSP")).sum()), 16)
        self.assertEqual(int((region["op"] == vz_lib.Runtime.OPS.index("QMV")).sum()), 16 * 8 * 3)   # 8 experts x 3
        rq = region[region["op"] == vz_lib.Runtime.OPS.index("QMV")]
        self.assertEqual(len(set(zip(rq["layer"], rq["expert"]))), 16 * 8)   # 8 distinct experts in each layer

    def test_simulator_deterministic_and_monotonic(self):
        _, _, tr, _ = self.trace_run(self.q, QWEN, self.ids)
        base = PRESETS["fpga_hbm_32t"]
        a, b = Sim(base).run(tr), Sim(base).run(tr)
        self.assertEqual(a["cycles"], b["cycles"])
        fast = Sim(dataclasses.replace(base, bank_bytes_per_cycle=base.bank_bytes_per_cycle * 4)).run(tr)
        self.assertLess(fast["cycles"], a["cycles"])
        tiny = Sim(dataclasses.replace(base, bank_capacity_mb=0.01)).run(tr)     # nothing fits: every weight via DMA
        self.assertGreater(tiny["weight_bytes_dma"], 0.9 * (a["weight_bytes_bank"] + a["weight_bytes_dma"]))
        self.assertGreater(tiny["cycles"], a["cycles"])
        emb = int(tr[tr["op"] == vz_lib.Runtime.OPS.index("EMB")]["w_bytes"].sum())
        self.assertEqual(a["weight_bytes_dma"], emb)                 # only embedding rows are fetched; matrices resident

    def test_striped_expert_placement_reduces_idle_tiles(self):
        ids = np.load("/home/user/models/data/olmoe_code_eval.npy")[:24].tolist()
        _, _, tr, _ = self.trace_run(self.o, OLMOE, ids, decode=2)
        base = PRESETS["void_pim_128t"]
        grouped = Sim(base).run(tr)
        striped = Sim(dataclasses.replace(base, expert_groups=1)).run(tr)
        self.assertLess(striped["cycles"], grouped["cycles"])
        self.assertLess(striped["idle_tile_cycles"] / (striped["cycles"] * base.tiles),
                        grouped["idle_tile_cycles"] / (grouped["cycles"] * base.tiles))

    def test_backend_registry_and_fpga_refusal(self):
        self.assertTrue(vz_lib.Runtime.backend_info(0)["available"])
        f = vz_lib.Runtime.backend_info(2)
        self.assertEqual(f["name"], "fpga")
        self.assertFalse(f["available"])
        m = vz_lib.Model(QWEN, mode=vz_lib.MODE_RAM, max_seq=16)
        self.addCleanup(m.close)
        rt = vz_lib.Runtime(self.q, m, max_t=8, max_seq=16)
        self.addCleanup(rt.close)
        with self.assertRaisesRegex(RuntimeError, "not available"):
            rt.set_backend("fpga")
        rt.run(self.ids[:4], pos=0)                                   # still on the CPU reference


class TestKernelCurve(unittest.TestCase):
    """phase 17: the measured kernel-cost curve reproduces its own measurement points and is monotonic"""

    def test_curve_matches_measurements(self):
        import json
        sys.path.insert(0, os.path.join(ROOT, "tools", "void_sim"))
        import sim
        c = sim.CPU4_CURVE
        dt = {"q4g64": 2, "q8g64": 1, "f32": 0}
        for line in open(os.path.join(ROOT, "results", "phase17", "sim", "kernel_bench_sizes.jsonl")):
            r = json.loads(line)
            if r["mode"] != "cold" or r["T"] != 1:
                continue
            est = sim.kernel_curve_us(c, dt[r["dtype"]], 1, r["M"], r["K"])
            self.assertLess(abs(est - r["us_per_call"]) / r["us_per_call"], 0.15, r)
        for d in (0, 1, 2):
            ts = [sim.kernel_curve_us(c, d, T, 2048, 2048) for T in (1, 2, 4, 16, 64, 128)]
            self.assertEqual(ts, sorted(ts))
            ms = [sim.kernel_curve_us(c, d, 1, M, 2048) for M in (128, 1024, 4096, 16384, 50304)]
            self.assertEqual(ms, sorted(ms))
        self.assertIn("cpu4_kernel_curve", sim.PRESETS)



class TestExpertParallel(unittest.TestCase):
    """S2: expert-parallel dispatch model (one expert per worker, measured contention table)"""
    CURVE = os.path.join(ROOT, "results", "s2", "cpu_kernel_curve.json")

    def setUp(self):
        from sim import host_presets
        if not os.path.exists(self.CURVE):
            self.fail("results/s2/cpu_kernel_curve.json missing (tools/void_sim/measure_cpu.py)")
        self.ps = host_presets(self.CURVE)

    def region(self, n_exp, rows=1):
        recs = []
        for e in range(n_exp):
            for pc, (M, K) in enumerate(((1024, 2048), (1024, 2048), (2048, 1024))):
                recs.append(dict(op=3, flags=1, expert=e, layer=0, pc=100 + pc, rows=rows, in_cols=K, out_cols=M,
                                 w_dtype=2, w_M=M, w_K=K, w_bytes=M * K // 2 + M * K // 16, o=[0] * 6, ctx=0, n_assign=0))
            recs.append(dict(op=4, flags=1, expert=e, layer=-1, pc=110, rows=rows, in_cols=1024, out_cols=1024, w_dtype=-1,
                             w_M=0, w_K=0, w_bytes=0, o=[0] * 6, ctx=0, n_assign=0))
        dsp = dict(op=10, flags=0, expert=-1, layer=0, pc=5, rows=1, in_cols=2048, out_cols=2048, w_dtype=-1, w_M=0,
                   w_K=0, w_bytes=0, o=[1, 2, 3, 4, 0xFFFF, 0xFFFF], ctx=0, n_assign=8 * rows)
        return recs + [dsp]

    def test_rounds_of_four(self):
        """8 equal experts on 4 workers take 2 rounds; 4 experts take 1 round; serial (no EP) takes 8 expert times"""
        sim = Sim(self.ps["cpu4_expert_parallel"])
        t8 = sim.run(self.region(8))["cycles"]
        t4 = Sim(self.ps["cpu4_expert_parallel"]).run(self.region(4))["cycles"]
        self.assertAlmostEqual(t8 / t4, 2.0, delta=0.15)
        ser = Sim(self.ps["cpu4_curve_host"]).run(self.region(8))["cycles"]
        self.assertGreater(ser, t8)

    def test_large_T_falls_back_to_serial(self):
        """above par_t the runtime runs experts one after another: the model must too"""
        a = dataclasses.replace(self.ps["cpu4_expert_parallel"], par_t=0)
        b = self.ps["cpu4_curve_host"]
        self.assertEqual(Sim(a).run(self.region(8))["cycles"], Sim(b).run(self.region(8))["cycles"])

    def test_s2_acceptance_recorded(self):
        """the S2 run (results/s2/sim_programs_s2.json): OLMoE decode error <= 15 % vs the measured median, without
        any parameter taken from model-level runs"""
        import json
        d = json.load(open(os.path.join(ROOT, "results", "s2", "sim_programs_s2.json")))
        e = d["programs"]["olmoe"]
        self.assertTrue(e["correct_vs_engine"])
        med = e["measured_cpu_decode_ms_per_token_median"]
        sim = e["simulated"]["cpu4_expert_parallel"]["decode"]["simulated_ms_per_token"]
        self.assertLessEqual(abs(sim / med - 1), 0.15)

if __name__ == "__main__":
    unittest.main(verbosity=2)
