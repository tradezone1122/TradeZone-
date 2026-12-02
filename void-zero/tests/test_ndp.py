#!/usr/bin/env python3
"""Phase 8.1: near-data expert execution prototype (emulated device process).

Proves on the real OLMoE Q4 model: results bit-identical to the engine's local path (prefill and decode);
the host reads no expert bytes from storage; device faults, a killed device and oversized requests fall back
to the local path with identical results; interface traffic is counted.

    python3 tests/test_ndp.py
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_lib  # noqa: E402

VZM = "/home/user/models/vzm/olmoe-1b-7b-q4.vzm"
DATA = "/home/user/models/data/olmoe_en_wiki_eval.npy"


@unittest.skipUnless(os.path.exists(VZM) and os.path.exists(DATA), "OLMoE model not available")
class TestNDP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = np.load(DATA)[:48].tolist()
        r = vz_lib.Model(VZM, mode=vz_lib.MODE_RAM, max_seq=64)
        cls.ref = cls.run_seq(r)
        r.close()
        cls.dev = vz_lib.NDP(VZM, units=8, max_t=64, timeout_ms=20000)

    @classmethod
    def tearDownClass(cls):
        cls.dev.close()

    @classmethod
    def run_seq(cls, m):
        out = [m.forward(cls.ids[:32], 0, all_logits=True)]
        out += [m.forward([t], 32 + i) for i, t in enumerate(cls.ids[32:40])]
        return out

    def host(self):
        m = vz_lib.Model(VZM, mode=vz_lib.MODE_STREAM, max_seq=64, lazy=True)
        L = m.h.n_layers
        m.set_plan([1] * L, [1] * L, True)
        m.preload()
        self.addCleanup(m.close)
        return m

    def test_bit_identical_and_no_expert_reads(self):
        m = self.host()
        m.reset_stats()
        m.set_offload(self.dev)
        out = self.run_seq(m)
        for a, b in zip(self.ref, out):
            self.assertTrue(np.array_equal(a, b))
        st, os_ = m.stats(), m.offload_stats()
        self.assertEqual(st["expert_bytes_read"], 0, "host read expert weights although the device owns them")
        self.assertEqual(os_["fallbacks"], 0)
        self.assertEqual(os_["calls"], 16 * 9)
        # interface: per decode token per layer ~ d*4 in + d*4 out (+ routing), far below the expert bytes
        self.assertLess(os_["bytes_to_device"] + os_["bytes_from_device"], 12e6)
        m.set_offload(None)

    def test_device_fault_falls_back_identically(self):
        m = self.host()
        m.set_offload(self.dev)
        self.dev.inject_fault(5)
        out = self.run_seq(m)
        for a, b in zip(self.ref, out):
            self.assertTrue(np.array_equal(a, b))
        self.assertEqual(m.offload_stats()["fallbacks"], 5)
        m.set_offload(None)

    def test_request_too_large_falls_back(self):
        d = vz_lib.NDP(VZM, units=2, max_t=4)            # prefill of 32 tokens exceeds max_t
        self.addCleanup(d.close)
        m = self.host()
        m.set_offload(d)
        out = self.run_seq(m)
        for a, b in zip(self.ref, out):
            self.assertTrue(np.array_equal(a, b))
        self.assertEqual(m.offload_stats()["fallbacks"], 16)  # the 16 prefill layers only
        m.set_offload(None)

    def test_killed_device_detected_and_fallback(self):
        d = vz_lib.NDP(VZM, units=4, max_t=64, timeout_ms=2000)
        self.addCleanup(d.close)
        m = self.host()
        m.set_offload(d)
        d.kill_device()
        out = self.run_seq(m)
        for a, b in zip(self.ref, out):
            self.assertTrue(np.array_equal(a, b))
        self.assertEqual(d.stats()["alive"], 0)
        self.assertIn("did not answer", d.error())
        m.set_offload(None)

    def test_unit_count_does_not_change_results(self):
        d = vz_lib.NDP(VZM, units=3, max_t=64)
        self.addCleanup(d.close)
        st = d.stats()
        self.assertEqual(st["bank_bytes"], self.dev.stats()["bank_bytes"])
        m = self.host()
        m.set_offload(d)
        out = self.run_seq(m)
        for a, b in zip(self.ref, out):
            self.assertTrue(np.array_equal(a, b))
        m.set_offload(None)


@unittest.skipUnless(os.path.exists(VZM) and os.path.exists(DATA), "OLMoE model not available")
class TestExpertParallel(unittest.TestCase):
    """phase 8.1 kernel scheduling change: experts in parallel for T <= 16 must not change any bit"""

    def test_bit_identical_ram_and_stream(self):
        ids = np.load(DATA)[:64].tolist()
        for mode in (vz_lib.MODE_RAM, vz_lib.MODE_STREAM):
            outs = []
            for par in (0, 1):
                m = vz_lib.Model(VZM, mode=mode, max_seq=96, lazy=True)
                if mode == vz_lib.MODE_STREAM:
                    m.set_plan([1] * m.h.n_layers, [24] * m.h.n_layers, True)
                    m.preload()
                m.set_expert_parallel(par)
                o = [m.forward(ids[:40], 0, all_logits=True), m.forward(ids[40:48], 40, all_logits=True)]  # T=40, T=8
                o += [m.forward([t], 48 + i) for i, t in enumerate(ids[48:56])]
                outs.append(o)
                m.close()
            for a, b in zip(*outs):
                self.assertTrue(np.array_equal(a, b))


if __name__ == "__main__":
    unittest.main(verbosity=2)
