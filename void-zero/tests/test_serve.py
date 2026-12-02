#!/usr/bin/env python3
"""Final audit: KV sessions and the multi-request scheduler (tools/vz_serve.py).

* each request served interleaved with others yields exactly the tokens it yields when run alone (greedy);
* sessions are isolated (writing one never changes another's positions), reusable and freed;
* admission control: oversize requests refused, requests beyond max_active queued;
* inactive sessions' KV pages count against the engine memory accounting; set_kv is refused while sessions exist.

    python3 tests/test_serve.py
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_lib  # noqa: E402
import vz_serve  # noqa: E402

VZM = os.environ.get("VZ_SERVE_MODEL", "/home/user/models/vzm/qwen2.5-0.5b-q4.vzm")


@unittest.skipUnless(os.path.exists(VZM), f"model {VZM} not present")
class TestServe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = vz_lib.Model(VZM, max_seq=256)
        rng = np.random.default_rng(3)
        cls.prompts = [list(rng.integers(100, 20000, n)) for n in (9, 21, 14)]

    @classmethod
    def tearDownClass(cls):
        cls.m.close()

    def test_interleaved_equals_alone(self):
        ref = [vz_serve.run_alone(self.m, p, 6, chunk=8) for p in self.prompts]
        s = vz_serve.Scheduler(self.m, max_active=2, prefill_chunk=8)      # 3 requests, 2 sessions: queueing + reuse
        for p in self.prompts:
            s.submit(p, 6)
        done = sorted(s.run(), key=lambda r: r.rid)
        self.assertEqual([r.state for r in done], ["done"] * 3)
        for r in done:
            self.assertEqual(r.out, ref[r.rid], f"request {r.rid}")
        self.assertLessEqual(len(set(r.sid for r in done)), 2)

    def test_batched_equals_alone(self):
        """S1: batched decode (one vz_llm_forward_batch per step over all decoding requests) == each request alone"""
        ref = [vz_serve.run_alone(self.m, p, 7, chunk=8) for p in self.prompts]
        s = vz_serve.Scheduler(self.m, max_active=3, prefill_chunk=8, batched=True)
        for p in self.prompts:
            s.submit(p, 7)
        done = sorted(s.run(), key=lambda r: r.rid)
        self.assertEqual([r.state for r in done], ["done"] * 3)
        for r in done:
            self.assertEqual(r.out, ref[r.rid], f"request {r.rid}")
        self.assertGreater(s.batch_steps, 0)
        self.assertGreater(s.batch_rows / s.batch_steps, 1.0)                # really batched

    def test_forward_batch_logits_bit_identical(self):
        m = self.m
        m.session_switch(0)
        sids, refs, toks = [], [], []
        for p in self.prompts:
            m.kv_release(0)
            lg = m.forward(p, 0)
            t = int(np.argmax(lg))
            refs.append(m.forward([t], len(p)))
            toks.append(t)
        for p in self.prompts:
            sid = m.session_new()
            m.session_switch(sid)
            m.kv_release(0)
            m.forward(p, 0)
            sids.append(sid)
        m.session_switch(0)
        m.kv_release(0)
        out = m.forward_batch(sids, toks)
        self.assertEqual(m.session_current(), 0)                              # current session restored
        for i, sid in enumerate(sids):
            self.assertTrue(np.array_equal(out[i], refs[i]), f"row {i}")
            self.assertEqual(m.session_used(sid), len(self.prompts[i]) + 1)
        self.assertEqual(m.session_used(0), 0)
        with self.assertRaises(RuntimeError):
            m.forward_batch([sids[0], sids[0]], [1, 2])                       # same session twice
        with self.assertRaises(RuntimeError):
            m.forward_batch([sids[0], 62], [1, 2])                            # no such session
        for sid in sids:
            m.session_free(sid)

    def test_isolation_and_free(self):
        m = self.m
        m.session_switch(0)
        m.kv_release(0)
        a, b = m.session_new(), m.session_new()
        m.session_switch(a)
        m.forward(self.prompts[0], 0)
        m.session_switch(b)
        m.forward(self.prompts[1], 0)
        self.assertEqual(m.session_used(a), len(self.prompts[0]))
        self.assertEqual(m.session_used(b), len(self.prompts[1]))
        self.assertEqual(m.session_used(0), 0)
        # continuing session a gives the same logits as a fresh single-sequence run
        m.session_switch(a)
        la = m.forward([5], len(self.prompts[0]))
        m.session_switch(0)
        m.kv_release(0)
        m.forward(self.prompts[0], 0)
        l0 = m.forward([5], len(self.prompts[0]))
        self.assertTrue(np.array_equal(la, l0))
        mem_before = m.engine_mem()
        with self.assertRaises(RuntimeError):
            m.session_free(0)
        m.session_switch(a)
        with self.assertRaises(RuntimeError):
            m.session_free(a)                                               # active
        m.session_switch(0)
        m.session_free(a)
        m.session_free(b)
        self.assertLess(m.engine_mem(), mem_before)                         # parked pages were counted
        with self.assertRaises(RuntimeError):
            m.session_switch(a)
        m.kv_release(0)

    def test_set_kv_refused_with_sessions(self):
        m = self.m
        sid = m.session_new()
        with self.assertRaises(RuntimeError):
            m.set_kv(0, 64)
        m.session_free(sid)
        m.set_kv(0, 64)                                                     # allowed again

    def test_admission(self):
        s = vz_serve.Scheduler(self.m, max_active=1)
        r = s.submit(list(range(100, 350)), 10)                             # 260 > 256
        self.assertEqual(r.state, "refused")
        r2 = s.submit([], 3)
        self.assertEqual(r2.state, "refused")
        with self.assertRaises(ValueError):
            vz_serve.Scheduler(self.m, max_active=64)

    def test_session_limit(self):
        m = self.m
        ids = []
        try:
            with self.assertRaises(RuntimeError):
                for _ in range(70):
                    ids.append(m.session_new())
            self.assertEqual(len(ids), 63)
        finally:
            for i in ids:
                m.session_free(i)


if __name__ == "__main__":
    unittest.main(verbosity=1)
