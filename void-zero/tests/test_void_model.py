#!/usr/bin/env python3
"""Phase 9 M6: the full OLMoE-1B-7B model written in VOID LANG (lang/olmoe.void, entry `olmoe`), compiled by
voidc and executed by the VOID ISA runtime, against the existing VOID ZERO engine (vz_llm, RAM mode):
logits at every step (bit-exact), perplexity, greedy generation, memory, and failure recovery.

    python3 tests/test_void_model.py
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
DATA = "/home/user/models/data"


def nll(logits, targets):
    lg = logits.astype(np.float64)
    mx = lg.max(1, keepdims=True)
    lse = np.log(np.exp(lg - mx).sum(1)) + mx[:, 0]
    return float((lse - lg[np.arange(len(targets)), targets]).sum())


@unittest.skipUnless(os.path.exists(VZM), "OLMoE model not available")
class TestVoidModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vzx = os.path.join(tempfile.mkdtemp(prefix="voidmodel_"), "olmoe.vzx")
        compile_source(open(os.path.join(ROOT, "lang", "olmoe.void")).read(), cls.vzx, entry="olmoe")
        cls.m = vz_lib.Model(VZM, mode=vz_lib.MODE_RAM, max_seq=320)
        cls.rt = vz_lib.Runtime(cls.vzx, cls.m, max_t=128, max_seq=320)

    @classmethod
    def tearDownClass(cls):
        cls.rt.close()
        cls.m.close()

    def test_logits_every_step_three_domains(self):
        for dom in ("en_wiki", "code", "ar_wiki"):
            ids = np.load(f"{DATA}/olmoe_{dom}_eval.npy")[:56].tolist()
            for par in (False, True):
                self.rt.set_backend("cpu", par=par)
                ref = self.m.forward(ids[:40], 0, all_logits=True)
                out = self.rt.run(ids[:40], pos=0, out_all=True)
                self.assertTrue(np.array_equal(ref, out), f"{dom} prefill par={par}")
                for i, t in enumerate(ids[40:56]):
                    self.assertTrue(np.array_equal(self.m.forward([t], 40 + i), self.rt.run([t], pos=40 + i)[0]),
                                    f"{dom} decode step {i} par={par}")

    def test_perplexity_identical(self):
        ids = np.load(f"{DATA}/olmoe_ppl1024.npy")[:512].tolist()
        a = b = 0.0
        for s in range(0, len(ids) - 127, 128):
            w = ids[s:s + 128]
            a += nll(self.m.forward(w, 0, all_logits=True)[:-1], np.array(w[1:]))
            b += nll(self.rt.run(w, pos=0, out_all=True)[:-1], np.array(w[1:]))
        self.assertEqual(a, b)
        self.assertLess(np.exp(a / (4 * 127)), 40)

    def test_greedy_generation_identical(self):
        ids = np.load(f"{DATA}/olmoe_chat_eval.npy")[:24].tolist()
        def gen(step):
            out, lg = [], step(ids, 0)
            for i in range(32):
                t = int(np.argmax(lg))
                out.append(t)
                lg = step([t], len(ids) + i)
            return out
        a = gen(lambda toks, pos: self.m.forward(toks, pos))
        b = gen(lambda toks, pos: self.rt.run(toks, pos=pos)[0])
        self.assertEqual(a, b)

    def test_memory_accounting(self):
        st = self.rt.stats()
        # registers: 28 tensors sized for max_t=128; KV: 16 layers x 2 x 320 positions x 2048 x 4 B
        self.assertLess(st["register_bytes"], 64 << 20)
        self.assertEqual(st["kv_bytes"], 16 * 2 * 320 * 2048 * 4)

    def test_failure_recovery(self):
        ids = np.load(f"{DATA}/olmoe_code_eval.npy")[:20].tolist()
        ref = self.m.forward(ids[:16], 0)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            self.rt.run([10 ** 7], pos=0)                    # token id outside the vocabulary
        with self.assertRaises(RuntimeError):
            self.rt.run(ids[:16], pos=310)                    # beyond the KV capacity: refused
        self.assertTrue(np.array_equal(self.rt.run(ids[:16], pos=0)[0], ref))   # runtime still usable, same bits
        # near-data device dies in the middle of a generation: the runtime falls back, bits unchanged
        dev = vz_lib.NDP(VZM, units=4, max_t=128, timeout_ms=3000)
        try:
            self.rt.set_backend("ndp", dev, True)
            self.assertTrue(np.array_equal(self.rt.run(ids[:16], pos=0)[0], ref))
            want = [self.m.forward([t], 16 + i) for i, t in enumerate(ids[16:20])]
            for i, t in enumerate(ids[16:20]):
                if i == 2:
                    dev.kill_device()
                self.assertTrue(np.array_equal(self.rt.run([t], pos=16 + i)[0], want[i]))
            self.assertGreaterEqual(self.rt.stats()["ndp_fallbacks"], 1)
        finally:
            self.rt.set_backend("cpu", None, True)
            dev.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
