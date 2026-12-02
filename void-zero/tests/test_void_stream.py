#!/usr/bin/env python3
"""Phase 10B: VOID runtime on top of the existing storage-streaming engine (residency plan, O_DIRECT read-ahead
ring, expert LRU cache, memory limit, retries, checksums) — no duplicated I/O code.

    python3 tests/test_void_stream.py
"""
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_lib  # noqa: E402
from voidc import vzx  # noqa: E402
from voidc.voidc import compile_source  # noqa: E402

MD, DD = "/home/user/models/vzm/", "/home/user/models/data/"
OLMOE, QWEN = MD + "olmoe-1b-7b-q4.vzm", MD + "qwen2.5-0.5b-q4.vzm"


def rchar():
    for line in open("/proc/self/io"):
        if line.startswith("rchar:"):
            return int(line.split()[1])


@unittest.skipUnless(os.path.exists(OLMOE) and os.path.exists(QWEN), "models not available")
class TestVoidStream(unittest.TestCase):
    tmp = tempfile.mkdtemp(prefix="voidstream_")

    @classmethod
    def setUpClass(cls):
        cls.prog = {}
        for name, src, entry, vzm in (("olmoe", "olmoe", "olmoe", OLMOE), ("moe7", "olmoe", "moe_layer_7", OLMOE),
                                      ("qwen", "qwen2", None, QWEN)):
            out = os.path.join(cls.tmp, name + ".vzx")
            _, meta, _ = compile_source(open(os.path.join(ROOT, "lang", src + ".void")).read(), out, entry=entry, model_override=vzm)
            cls.prog[name] = (out, meta)
        cls.ids = np.load(DD + "olmoe_en_wiki_eval.npy")[:44].tolist()
        r = vz_lib.Model(OLMOE, mode=vz_lib.MODE_RAM, max_seq=64)
        cls.ref = cls.seq(lambda t, p, a: r.forward(t, p, all_logits=a))
        r.close()

    @classmethod
    def seq(cls, fwd):
        return [fwd(cls.ids[:32], 0, True)] + [fwd([t], 32 + i, False) for i, t in enumerate(cls.ids[32:44])]

    def stream_model(self, path=OLMOE, dense=16, slots=16):
        m = vz_lib.Model(path, mode=vz_lib.MODE_STREAM, max_seq=64, lazy=True)
        L = m.h.n_layers
        m.set_plan([1 if i < dense else 0 for i in range(L)], [slots] * L if m.h.n_experts else None, True)
        m.preload()
        self.addCleanup(m.close)
        return m

    def runtime(self, m, name="olmoe"):
        rt = vz_lib.Runtime(self.prog[name][0], m, max_t=64, max_seq=64)
        self.addCleanup(rt.close)
        return rt

    def void_seq(self, rt):
        return self.seq(lambda t, p, a: (rt.run(t, pos=p, out_all=a) if a else rt.run(t, pos=p)[0]))

    def test_bit_exact_under_several_plans(self):
        for dense, slots in ((16, 16), (0, 8), (6, 64)):
            m = self.stream_model(dense=dense, slots=slots)
            got = self.void_seq(self.runtime(m))
            for a, b in zip(self.ref, got):
                self.assertTrue(np.array_equal(a, b), f"dense={dense} slots={slots}")

    def test_same_storage_traffic_as_engine(self):
        """the runtime reuses the engine's I/O path: same plan + same tokens => same bytes and cache hits"""
        res = []
        for use_void in (False, True):
            m = self.stream_model(dense=4, slots=12)
            m.reset_stats()
            if use_void:
                self.void_seq(self.runtime(m))
            else:
                m.set_expert_parallel(True)
                self.seq(lambda t, p, a: m.forward(t, p, all_logits=a))
            st = m.stats()
            res.append((st["expert_hits"], st["expert_misses"], st["expert_bytes_read"], st["dense_bytes_read"]))
        self.assertEqual(res[0][:3], res[1][:3])             # expert cache: identical, deterministic
        # dense layers stream through a read-ahead ring of 3 slots: how far the I/O threads read ahead past the
        # last consumed layer depends on thread timing, so the totals may differ by at most the ring's content
        self.assertLessEqual(abs(res[0][3] - res[1][3]), 3 * 10.5e6)

    def test_partial_program_cycles_stream_order(self):
        m = self.stream_model(dense=0, slots=16)
        rt = self.runtime(m, "moe7")
        r = vz_lib.Model(OLMOE, mode=vz_lib.MODE_RAM, max_seq=64)
        self.addCleanup(r.close)
        for step in range(3):
            cap = {}
            r.capture(cap)
            r.forward(self.ids[step:step + 4], step)
            r.capture(None)
            mid = (cap[("layer_out", 6)] + cap[("attn_out", 7)]).reshape(4, -1).astype(np.float32)
            rt.set_input(self.prog["moe7"][1]["inputs"]["x"], mid)
            self.assertTrue(np.array_equal(rt.run(T=4), cap[("mlp_out", 7)].reshape(4, -1)))
        self.assertEqual(rt.stats()["layers_cycled"], 3 * 15)

    def test_dense_model_streamed(self):
        ids = np.load(DD + "qwen_eval.npy")[:40].tolist()
        r = vz_lib.Model(QWEN, mode=vz_lib.MODE_RAM, max_seq=64)
        self.addCleanup(r.close)
        ref = [r.forward(ids[:30], 0, all_logits=True)] + [r.forward([t], 30 + i) for i, t in enumerate(ids[30:40])]
        m = self.stream_model(QWEN, dense=0)
        rt = self.runtime(m, "qwen")
        got = [rt.run(ids[:30], pos=0, out_all=True)] + [rt.run([t], pos=30 + i)[0] for i, t in enumerate(ids[30:40])]
        for a, b in zip(ref, got):
            self.assertTrue(np.array_equal(a, b))
        self.assertGreater(m.stats()["bytes_read"], 0)

    def tearDown(self):
        vz_lib.Model.inject_fault(1, 0)
        vz_lib.Model.inject_fault(2, 0)

    def test_io_failures_retry_report_recover(self):
        m = self.stream_model(dense=0, slots=8)
        rt = self.runtime(m)
        vz_lib.Model.inject_fault(1, 2)                      # transient: absorbed by the engine's retries
        self.assertTrue(np.array_equal(rt.run(self.ids[:32], pos=0, out_all=True), self.ref[0]))
        vz_lib.Model.inject_fault(1, 10 ** 6)                # persistent: reported as an error, no crash
        with self.assertRaisesRegex(RuntimeError, "unavailable|failed"):
            rt.run(self.ids[:32], pos=0, out_all=True)
        vz_lib.Model.inject_fault(1, 0)                      # device back: the same runtime works, same bits
        got = self.void_seq(rt)
        for a, b in zip(self.ref, got):
            self.assertTrue(np.array_equal(a, b))

    def test_corruption_detected(self):
        """the engine verifies checksums when a layer becomes resident (not on every streamed read)"""
        m = vz_lib.Model(OLMOE, mode=vz_lib.MODE_STREAM, max_seq=64, lazy=True)
        self.addCleanup(m.close)
        m.set_plan([1] * 16, [8] * 16, True)                 # resident layers are loaded on first use
        rt = self.runtime(m)
        vz_lib.Model.inject_fault(2, 1)                      # one corrupted load: checksum catches, re-read fixes
        self.assertTrue(np.array_equal(rt.run(self.ids[:32], pos=0, out_all=True), self.ref[0]))
        self.assertGreater(m.stats()["recoveries"], 0)
        m2 = vz_lib.Model(OLMOE, mode=vz_lib.MODE_STREAM, max_seq=64, lazy=True)
        self.addCleanup(m2.close)
        m2.set_plan([1] * 16, [8] * 16, True)
        rt2 = self.runtime(m2)
        vz_lib.Model.inject_fault(2, 10 ** 6)                # stays corrupted: refused, never computed with
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            rt2.run(self.ids[:32], pos=0, out_all=True)
        vz_lib.Model.inject_fault(2, 0)
        self.assertTrue(np.array_equal(rt2.run(self.ids[:32], pos=0, out_all=True), self.ref[0]))

    def test_memory_limit_enforced(self):
        m = vz_lib.Model(OLMOE, mode=vz_lib.MODE_STREAM, max_seq=64, lazy=True)
        self.addCleanup(m.close)
        m.set_mem_limit(900 << 20)
        L = m.h.n_layers
        with self.assertRaises(RuntimeError):                # plan larger than the limit: refused before allocating
            m.set_plan([1] * L, [64] * L, True)
        m.set_plan([1] * L, [8] * L, True)
        m.preload()
        rt = self.runtime(m)
        got = self.void_seq(rt)
        for a, b in zip(self.ref, got):
            self.assertTrue(np.array_equal(a, b))
        self.assertLessEqual(m.engine_mem(), 900 << 20)

    def test_metadata_only_compile(self):
        before = rchar()
        compile_source(open(os.path.join(ROOT, "lang", "olmoe.void")).read(), os.path.join(self.tmp, "meta.vzx"), entry="olmoe")
        self.assertLess(rchar() - before, 16 << 20)          # the 4 GB model file is never read for compilation

    def test_out_of_order_layers_refused_in_stream_mode(self):
        p = vzx.Program()
        x, y = p.reg("x", 2048), p.reg("y", 2048)
        p.ins("QMV", (y, x), (p.weight("blk.5.wq"),))
        p.ins("QMV", (x, y), (p.weight("blk.2.wq"),))
        p.ins("END")
        path = p.save(os.path.join(self.tmp, "ooo.vzx"))
        m = self.stream_model(dense=0, slots=8)
        with self.assertRaisesRegex(RuntimeError, "layers in order"):
            vz_lib.Runtime(path, m)
        r = vz_lib.Model(OLMOE, mode=vz_lib.MODE_RAM, max_seq=8)   # fine on a RAM model
        self.addCleanup(r.close)
        vz_lib.Runtime(path, r).close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
