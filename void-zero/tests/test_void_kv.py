#!/usr/bin/env python3
"""Phase 10E task 2: VOID runtime on the engine's paged KV cache.
F32 pages: exact (bit-identical to the engine and to the runtime's own contiguous KV).
INT8 pages: APPROXIMATE — identical to the engine's own INT8 path, different from F32 (error measured, not hidden).
Also: allocation only for positions actually written, memory-limit refusal + recovery, release and reuse.

    python3 tests/test_void_kv.py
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

MD, DD = "/home/user/models/vzm/", "/home/user/models/data/"
CASES = {"qwen": ("qwen2", None, MD + "qwen2.5-0.5b-q4.vzm", DD + "qwen_eval.npy"),
         "olmoe": ("olmoe", "olmoe", MD + "olmoe-1b-7b-q4.vzm", DD + "olmoe_code_eval.npy")}


@unittest.skipUnless(all(os.path.exists(c[2]) for c in CASES.values()), "models not available")
class TestVoidKV(unittest.TestCase):
    tmp = tempfile.mkdtemp(prefix="voidkv_")

    def prog(self, case):
        src, entry, vzm, _ = CASES[case]
        out = os.path.join(self.tmp, case + ".vzx")
        if not os.path.exists(out):
            compile_source(open(os.path.join(ROOT, "lang", src + ".void")).read(), out, entry=entry, model_override=vzm)
        return out

    def pair(self, case, kv_type=0, max_seq=320):
        vzm = CASES[case][2]
        e = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=max_seq)
        m = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=max_seq)
        for x in (e, m):
            self.addCleanup(x.close)
            if kv_type:
                x.set_kv(kv_type)
        rt = vz_lib.Runtime(self.prog(case), m, max_t=128, max_seq=max_seq)
        self.addCleanup(rt.close)
        rt.set_kv_mode(True)
        return e, m, rt

    def seq(self, step, ids, n0=40, n1=20):
        return [step(ids[:n0], 0, True)] + [step([t], n0 + i, False) for i, t in enumerate(ids[n0:n0 + n1])]

    def test_f32_pages_exact(self):
        for case in CASES:
            ids = np.load(CASES[case][3]).tolist()
            e, m, rt = self.pair(case)
            ref = self.seq(lambda t, p, a: e.forward(t, p, all_logits=a), ids)
            got = self.seq(lambda t, p, a: rt.run(t, pos=p, out_all=a) if a else rt.run(t, pos=p)[0], ids)
            for a, b in zip(ref, got):
                self.assertTrue(np.array_equal(a, b), case)
            self.assertEqual(rt.stats()["kv_bytes"], 0)        # the runtime did not allocate its own KV

    def test_int8_pages_match_engine_int8_and_are_approximate(self):
        ids = np.load(CASES["qwen"][3]).tolist()
        e, m, rt = self.pair("qwen", kv_type=vz_lib.Model.KV_Q8)
        ref = self.seq(lambda t, p, a: e.forward(t, p, all_logits=a), ids)
        got = self.seq(lambda t, p, a: rt.run(t, pos=p, out_all=a) if a else rt.run(t, pos=p)[0], ids)
        for a, b in zip(ref, got):
            self.assertTrue(np.array_equal(a, b))                # same approximate arithmetic as the engine
        f = vz_lib.Model(CASES["qwen"][2], mode=vz_lib.MODE_RAM, max_seq=320)
        self.addCleanup(f.close)
        exact = self.seq(lambda t, p, a: f.forward(t, p, all_logits=a), ids)
        rel = max(float(np.abs(a - b).max() / np.abs(b).max()) for a, b in zip(got, exact))
        self.assertGreater(rel, 0.0)                            # INT8 KV is NOT bit-identical: documented
        # its size is measured (not bounded here): on Qwen2.5 it is large — see results/phase10e/kv/kv_bench.json

    def test_allocates_only_written_positions(self):
        e, m, rt = self.pair("qwen", max_seq=2048)
        ids = np.load(CASES["qwen"][3]).tolist()
        rt.run(ids[:100], pos=0)
        h = m.h
        page_bytes = 64 * h.n_kv * h.head_dim * 4
        self.assertEqual(m.stats()["kv_cache_bytes"], h.n_layers * 2 * 2 * page_bytes)   # 2 pages of 64 for 100 positions

    def test_memory_pressure_refusal_and_recovery(self):
        e, m, rt = self.pair("qwen", max_seq=1024)
        ids = (np.load(CASES["qwen"][3]).tolist() * 8)[:600]
        m.set_kv_reserve(256)
        rt.run(ids[:100], pos=0)
        rt.run(ids[100:200], pos=100)
        with self.assertRaisesRegex(RuntimeError, "KV write refused"):
            rt.run(ids[200:300], pos=200)                      # beyond the reservation: refused, not killed
        m.set_kv_reserve(600)                                  # budget raised (e.g. by the budget engine)
        e.forward(ids[:100], 0)
        e.forward(ids[100:200], 100)
        ref = e.forward(ids[200:300], 200)
        self.assertTrue(np.array_equal(rt.run(ids[200:300], pos=200)[0], ref))

    def test_release_and_reuse(self):
        e, m, rt = self.pair("qwen", max_seq=512)
        ids = np.load(CASES["qwen"][3]).tolist()
        rt.run(ids[:128], pos=0)
        before = m.stats()["kv_cache_bytes"]
        m.kv_release(64)                                       # keep the first 64 positions (one page)
        self.assertLess(m.stats()["kv_cache_bytes"], before)
        ref = e.forward(ids[:64], 0)
        ref = e.forward(ids[64:96], 64)
        self.assertTrue(np.array_equal(rt.run(ids[64:96], pos=64)[0], ref))


if __name__ == "__main__":
    unittest.main(verbosity=2)
