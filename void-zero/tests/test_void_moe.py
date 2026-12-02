#!/usr/bin/env python3
"""Phase 9 M5: a complete OLMoE MoE layer written in VOID LANG (lang/olmoe.void), compiled by voidc and executed
by the VOID ISA runtime, compared bit for bit with the existing engine (vz_llm's mlp_out of the same layer).
Backends: CPU reference (serial and expert-parallel) and the NDP device of phase 8.1 (an EMULATION, separate
process). Failures of the device fall back to the CPU region with identical results.

    python3 tests/test_void_moe.py
"""
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_lib  # noqa: E402
from voidc.voidc import compile_source  # noqa: E402

VZM = "/home/user/models/vzm/olmoe-1b-7b-q4.vzm"
DATA = "/home/user/models/data/olmoe_code_eval.npy"
LAYERS = (0, 7, 15)


@unittest.skipUnless(os.path.exists(VZM) and os.path.exists(DATA), "OLMoE model not available")
class TestVoidMoE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="voidmoe_")
        src = open(os.path.join(ROOT, "lang", "olmoe.void")).read()
        cls.prog = {}
        for l in LAYERS:
            out = os.path.join(cls.tmp, f"moe{l}.vzx")
            _, meta, _ = compile_source(src, out, entry=f"moe_layer_{l}")
            cls.prog[l] = (out, meta)
        cls.m = vz_lib.Model(VZM, mode=vz_lib.MODE_RAM, max_seq=96)
        ids = np.load(DATA)[:48].tolist()
        # engine reference: prefill 32, then a chunk of 8, then 3 single-token steps
        cls.cases = []
        pos = 0
        for chunk in (ids[:32], ids[32:40], [ids[40]], [ids[41]], [ids[42]]):
            cap = {}
            cls.m.capture(cap)
            cls.m.forward(chunk, pos)
            cls.m.capture(None)
            T = len(chunk)
            for l in LAYERS:
                prev = cap[("embed", -1)] if l == 0 else cap[("layer_out", l - 1)]
                mid = (prev + cap[("attn_out", l)]).reshape(T, -1).astype(np.float32)
                cls.cases.append((l, T, mid, cap[("mlp_out", l)].reshape(T, -1).copy()))
            pos += T

    @classmethod
    def tearDownClass(cls):
        cls.m.close()

    def runtime(self, l):
        rt = vz_lib.Runtime(self.prog[l][0], self.m, max_t=64, max_seq=96)
        self.addCleanup(rt.close)
        return rt

    def check_all(self, backend="cpu", par=True, ndp=None, fault=0):
        rts = {l: self.runtime(l) for l in LAYERS}
        for rt in rts.values():
            rt.set_backend(backend, ndp, par)
        if fault and ndp:
            ndp.inject_fault(fault)
        for l, T, mid, ref in self.cases:
            rt = rts[l]
            rt.set_input(self.prog[l][1]["inputs"]["x"], mid)
            out = rt.run(T=T)
            self.assertTrue(np.array_equal(out, ref), f"layer {l} T={T} backend={backend} par={par}")
        return rts

    def test_cpu_serial_bit_exact(self):
        self.check_all("cpu", par=False)

    def test_cpu_expert_parallel_bit_exact(self):
        self.check_all("cpu", par=True)

    def test_ndp_backend_bit_exact_and_movement(self):
        dev = vz_lib.NDP(VZM, units=8, max_t=64)
        self.addCleanup(dev.close)
        rts = self.check_all("ndp", par=True, ndp=dev)
        st = [rt.stats() for rt in rts.values()]
        self.assertEqual(sum(s["ndp_fallbacks"] for s in st), 0)
        self.assertEqual(dev.stats()["requests"], len(self.cases))
        moved = sum(s["ndp_bytes_to"] + s["ndp_bytes_from"] for s in st)
        tokens = sum(T for _, T, _, _ in self.cases)
        # interface traffic: ~16.5 KB per token per layer, versus 3.54 MB per selected expert
        self.assertLess(moved / tokens, 20_000)

    def test_ndp_faults_fall_back_bit_exact(self):
        dev = vz_lib.NDP(VZM, units=4, max_t=64)
        self.addCleanup(dev.close)
        rts = self.check_all("ndp", par=True, ndp=dev, fault=4)
        self.assertEqual(sum(rt.stats()["ndp_fallbacks"] for rt in rts.values()), 4)

    def test_ndp_device_killed_falls_back(self):
        dev = vz_lib.NDP(VZM, units=2, max_t=64, timeout_ms=2000)
        self.addCleanup(dev.close)
        dev.kill_device()
        self.check_all("ndp", par=False, ndp=dev)
        self.assertEqual(dev.stats()["alive"], 0)

    def test_reproducible(self):
        rt = self.runtime(7)
        l, T, mid, ref = next(c for c in self.cases if c[0] == 7 and c[1] == 32)
        outs = []
        for _ in range(4):
            rt.set_input(self.prog[7][1]["inputs"]["x"], mid)
            outs.append(rt.run(T=T))
        self.assertTrue(all(np.array_equal(outs[0], o) for o in outs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
