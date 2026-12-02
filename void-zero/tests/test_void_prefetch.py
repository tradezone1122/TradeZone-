#!/usr/bin/env python3
"""Phase 10E task 1: predictive expert prefetch in the VOID runtime (VZX v1 opcode VPF -> the engine's pre-gating
prefetch and LRU expert cache). A prefetch is a hint: results must be bit-identical with it on or off; predictions
must be scored exactly as the engine scores its own; v0 programs keep working and a v0 file may not contain VPF.

    python3 tests/test_void_prefetch.py
"""
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_lib  # noqa: E402
from voidc import vzx  # noqa: E402
from voidc.voidc import compile_source  # noqa: E402

VZM = "/home/user/models/vzm/olmoe-1b-7b-q4.vzm"
IDS = "/home/user/models/data/olmoe_en_wiki_eval.npy"


@unittest.skipUnless(os.path.exists(VZM), "OLMoE model not available")
class TestVoidPrefetch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="voidpf_")
        src = open(os.path.join(ROOT, "lang", "olmoe.void")).read()
        cls.pf = os.path.join(cls.tmp, "olmoe_pf.vzx")
        cls.v0 = os.path.join(cls.tmp, "olmoe.vzx")
        compile_source(src, cls.pf, entry="olmoe_pf")
        compile_source(src, cls.v0, entry="olmoe")
        cls.ids = np.load(IDS)[:56].tolist()
        r = vz_lib.Model(VZM, mode=vz_lib.MODE_RAM, max_seq=64)
        cls.ref = [r.forward(cls.ids[:24], 0)] + [r.forward([t], 24 + i) for i, t in enumerate(cls.ids[24:56])]
        r.close()

    def stream(self, prefetch):
        m = vz_lib.Model(VZM, mode=vz_lib.MODE_STREAM, max_seq=64, lazy=True)
        self.addCleanup(m.close)
        m.set_plan([1] * 16, [12] * 16, True)                 # pre-gating needs the next layer's router resident
        m.preload()
        if prefetch:
            m.set_prefetch(1, lookahead=1, topn=8)
        return m

    def run_seq(self, step):
        return [step(self.ids[:24], 0)] + [step([t], 24 + i) for i, t in enumerate(self.ids[24:56])]

    def test_versions(self):
        self.assertEqual(vzx.read(self.pf)["version"], 1)
        self.assertEqual(vzx.read(self.v0)["version"], 0)
        self.assertEqual(sum(i["op"] == "PF" for i in vzx.read(self.pf)["insts"]), 16)

    def test_v1_opcode_rejected_in_v0_file(self):
        p = vzx.Program()
        x = p.reg("x", 2048)
        p.ins("PF", (x,), (0,))
        p.ins("END")
        p.version = 0
        path = p.save(os.path.join(self.tmp, "bad.vzx"))
        m = vz_lib.Model(VZM, mode=vz_lib.MODE_RAM, max_seq=8)
        self.addCleanup(m.close)
        with self.assertRaisesRegex(RuntimeError, "v1 opcode"):
            vz_lib.Runtime(path, m)

    def test_bit_identical_and_same_predictions_as_engine(self):
        # engine with prefetch on
        me = self.stream(True)
        me.set_expert_parallel(True)
        out_e = self.run_seq(lambda t, p: me.forward(t, p))
        se = me.stats()
        # VOID with prefetch hints
        mv = self.stream(True)
        rt = vz_lib.Runtime(self.pf, mv, max_t=64, max_seq=64)
        self.addCleanup(rt.close)
        out_v = self.run_seq(lambda t, p: rt.run(t, pos=p)[0])
        sv = mv.stats()
        for a, b, c in zip(self.ref, out_e, out_v):
            self.assertTrue(np.array_equal(a, b))
            self.assertTrue(np.array_equal(a, c))
        # predictions depend only on the hidden state: scored identically
        for k in ("pred_hits", "pred_true", "pred_n"):
            self.assertEqual(se[k], sv[k], k)
        self.assertGreater(sv["pred_n"], 0)
        self.assertGreater(sv["prefetch_issued"], 0)
        self.assertEqual(rt.stats()["prefetch_hints"], 32 * 16)

    def test_hint_is_noop_without_prefetch_or_on_ram(self):
        m = self.stream(False)
        rt = vz_lib.Runtime(self.pf, m, max_t=64, max_seq=64)
        self.addCleanup(rt.close)
        out = self.run_seq(lambda t, p: rt.run(t, pos=p)[0])
        self.assertEqual(m.stats()["prefetch_issued"], 0)
        r = vz_lib.Model(VZM, mode=vz_lib.MODE_RAM, max_seq=64)
        self.addCleanup(r.close)
        rt2 = vz_lib.Runtime(self.pf, r, max_t=64, max_seq=64)
        self.addCleanup(rt2.close)
        out2 = self.run_seq(lambda t, p: rt2.run(t, pos=p)[0])
        for a, b, c in zip(self.ref, out, out2):
            self.assertTrue(np.array_equal(a, b))
            self.assertTrue(np.array_equal(a, c))

    def test_v0_program_unchanged_on_v1_runtime(self):
        m = self.stream(True)
        rt = vz_lib.Runtime(self.v0, m, max_t=64, max_seq=64)
        self.addCleanup(rt.close)
        out = self.run_seq(lambda t, p: rt.run(t, pos=p)[0])
        for a, b in zip(self.ref, out):
            self.assertTrue(np.array_equal(a, b))
        self.assertEqual(m.stats()["prefetch_issued"], 0)    # no hints in a v0 program: nothing predicted


if __name__ == "__main__":
    unittest.main(verbosity=2)
