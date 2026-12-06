#!/usr/bin/env python3
"""R9: Kimi K3.1 Pro on the MULTI-ENGINE RTL (rtl/vz_multi_engine2.sv: 2 x 2 VC mesh, host + 3 x engine2), HDL-SIM.

The single-engine BF16 programs of R7 (tests/test_rtl_kimi_bf16_real.py: REAL layer-0 BF16 matrices self_attn.b_proj
[96, 7168] and self_attn.f_a_proj [128, 7168] as four Q4 planes, 4 QMVD + 3 ADD + SCALE) run UNMODIFIED through the
tensor-parallel scheduler tools/vz_tp.py (R2 protocol: COPYM multicast of x, WR2, resident programs, descriptor diffs):
every QMVD is split by rows over the 3 engines (each streams only its rows' planes from its own weight port), y slices
are gathered to engine 0 over the mesh, the element-wise tail runs on engine 0. Input: the REAL captured layer-0 input
(capture_paris.npz kda0.x, token 0).

Acceptance: y read back over the mesh == the single-engine device model bit for bit; engine 0's whole data memory ==
the single-engine model memory; every DONE status 0, nothing dropped, no timeout; y vs float64 W x < 2e-2 (int8
activation bound, as on one engine). Cycles: per-engine QMVD cycles from the DONE flits vs the single-engine run.
Labels: HDL-SIM (testbench memory models, latency 0; no frequency, not hardware). Needs network + verilator.
"""
import json
import os
import shutil
import sys
import tempfile
import time
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_a5 as A  # noqa: E402

CAP = os.path.join(ROOT, "results", "kimi_k31", "capture_paris.npz")
AW, QACT_AW = 16, 7
NAMES = {"b_proj": "language_model.model.layers.0.self_attn.b_proj.weight",
         "f_a_proj": "language_model.model.layers.0.self_attn.f_a_proj.weight"}
REC = {}


@unittest.skipUnless(shutil.which("verilator") and os.path.exists(CAP), "verilator or capture missing")
class TestKimiMultiEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import vz_kimi_hub as H
        try:
            got = H.KimiHub().get_many(list(NAMES.values()))
        except Exception as e:
            raise unittest.SkipTest(f"checkpoint not reachable: {e}")
        cls.W = {k: np.ascontiguousarray(got[n], np.float32) for k, n in NAMES.items()}
        cls.x = np.load(CAP)["kda0.x"][0].astype(np.float32)
        cls.tmp = tempfile.mkdtemp(prefix="kmulti_")
        import vz_multi as MU
        cls.MU = MU
        cls.exe = MU.compile_multi(X=2, Y=2, AW=AW, L=16, DMAX=2048, IAW=9, QACT_AW=QACT_AW, DDW=64)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(getattr(cls, "tmp", ""), True)
        if REC:
            json.dump(dict(label="HDL-SIM (Verilator) rtl/vz_multi_engine2.sv 2x2 VC mesh, 3 x engine2, R2 protocol; "
                                 "REAL Kimi layer-0 BF16 matrices + real captured input; testbench memories latency 0; "
                                 "cycles only, no frequency, not hardware", results=REC),
                      open(os.path.join(ROOT, "results", "kimi_k31", "multi_engine_kimi_hdl.json"), "w"), indent=1)

    def run_matrix(self, key):
        import vz_tp as TP
        MU = self.MU
        W, x = self.W[key], self.x
        M, K = W.shape
        d = A.bf16_q4_planes(W)
        img = A.ExtImage()
        offs = [(img.add(c), img.add(m)) for c, m in d["planes"]]
        ext = os.path.join(self.tmp, f"{key}.bin")
        img.write(ext)
        mem = np.zeros(1 << AW, np.uint32)
        X, Y, T0, PA = 8192, 16384, 24576, 4000
        mem[X:X + K] = x.view(np.uint32)
        mem[PA] = np.float32(d["post"]).view(np.uint32)
        prog = A.bf16_program(mem, 100, offs, M, K, X, Y, [T0, T0 + 2048, T0 + 4096], PA, blk=16)
        before = mem.copy()
        ref = mem.copy()
        ms = A.seq2_exec(ref, prog + [A.h2_ins("END")], A.read_bytes(ext), L=16, DMAX=2048, QACT_AW=QACT_AW)
        self.assertEqual(ms["err"], "done", ms)
        tp = TP.TPHost(NE=3, X=2, Y=2, multicast=True, two=True, resident=True, diff=True)
        tp.write_nonzero(0, before)
        tp.run_program(prog, before)
        tp.read(0, Y, M, tag=7)
        tp.wait_reads()
        N = 1 << AW
        tp.read(0, 0, N, tag=1)
        tp.wait_reads()
        t0 = time.time()
        rx, _, res, eng, so = MU.run_multi(self.exe, tp.h, ext, maxcyc=400000000)
        sim_s = time.time() - t0
        self.assertEqual(res["timeout"], 0, so[-2000:])
        self.assertEqual(res["dropped"], 0)
        dones = [f for _, f in rx if f["cmd"] == MU.DONE]
        self.assertEqual(len(dones), tp.n[MU.DONE])
        self.assertTrue(all(f["d0"] == 0 for f in dones))
        self.assertTrue(all(e["refused"] == 0 for e in eng))
        rd = {(f["tag"], f["addr"]): f["d1"] for _, f in rx if f["cmd"] == MU.RDATA}
        y = np.array([rd[(7, Y + i)] for i in range(M)], np.uint32)
        self.assertTrue(np.array_equal(y, ref[Y:Y + M]), "multi-engine y != single-engine model")
        full = np.array([rd[(1, a)] for a in range(N)], np.uint32)
        self.assertTrue(np.array_equal(full, ref), "engine 0 memory != single-engine model memory")
        r64 = W.astype(np.float64) @ x.astype(np.float64)
        rel = float(np.abs(y.view(np.float32) - r64).max() / np.abs(r64).max())
        self.assertLess(rel, 2e-2)
        REC[key] = dict(shape=[M, K], engines=3, qmvd_split=tp.stats["qmvd"], x_words_broadcast=tp.stats[
            "x_words_broadcast"], y_words_gathered=tp.stats["y_words_gathered"], copy_requests=tp.stats["copy_requests"],
            bit_exact_y=True, bit_exact_engine0_memory=True, rel_vs_float64=rel, testbench_cycles=res.get("cycles"),
            cycles_note="whole script incl. host loading engine 0 over the mesh and the 64 K-word read-back: NOT a "
                        "compute-speed figure", sim_wall_s=round(sim_s, 1))

    def test_b_proj_3_engines(self):
        self.run_matrix("b_proj")

    def test_f_a_proj_3_engines(self):
        self.run_matrix("f_a_proj")


if __name__ == "__main__":
    unittest.main()
