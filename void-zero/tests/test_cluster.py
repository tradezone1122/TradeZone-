#!/usr/bin/env python3
"""S6: multi-device runtime (tools/vz_cluster.py). The "devices" are separate CPU processes running the VOID runtime —
not VOID hardware. Checks: logits of 2- and 3-process pipelines are BIT-IDENTICAL to single-process execution
(tiny OLMoE / Qwen2 / OLMo fixtures, prefill + decode), layer placement, failure of a device process (SIGKILL) during
generation -> detection, restart, KV rebuild by replay, identical tokens; HTTP frontend; path confinement; and the real
Qwen2.5-0.5B model in two processes when its VZM is present.

    python3 tests/test_cluster.py
"""
import json
import os
import signal
import sys
import tempfile
import unittest
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import vz_cluster as VC  # noqa: E402
import vz_import as I  # noqa: E402
import vz_lib  # noqa: E402
from test_vz import write_tiny_olmo, write_tiny_olmoe, write_tiny_qwen2  # noqa: E402

QWEN = "/home/user/models/vzm/qwen2.5-0.5b-q4.vzm"
ENV1 = {"OMP_NUM_THREADS": "1"}


def single(vzm, ids, n_pre):
    m = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=64)
    out = [m.forward(ids[:n_pre], 0)] + [m.forward([t], n_pre + i) for i, t in enumerate(ids[n_pre:])]
    m.close()
    return out


class TestCluster(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="cluster_")
        cls.m = {}
        for name, w, q in (("olmoe", write_tiny_olmoe, "q4"), ("qwen2", write_tiny_qwen2, "q4"), ("olmo", write_tiny_olmo, "f32")):
            d = os.path.join(cls.tmp, name)
            os.makedirs(d)
            w(d)
            vzm = os.path.join(d, f"{name}.vzm")
            I.build(d, vzm, q, verify=False)
            cls.m[name] = vzm

    def lang(self, name):
        return os.path.join(ROOT, "lang", name + ".void")

    def test_stage_source_compiles_like_full(self):
        src = VC.stage_source(self.lang("olmoe"), 0, 2, True, True)
        self.assertIn("entry vz_stage(tokens", src)
        src = VC.stage_source(self.lang("qwen2"), 1, 2, False, False)
        self.assertIn("for l in 1 .. 2", src)

    def test_placement_balanced(self):
        st, L = VC.place_layers(self.m["olmoe"], 2)
        self.assertEqual(L, 2)
        self.assertEqual(st, [(0, 1), (1, 2)])
        if os.path.exists(QWEN):
            st, L = VC.place_layers(QWEN, 3)
            self.assertEqual((st[0][0], st[-1][1], len(st)), (0, 24, 3))
            self.assertTrue(all(b - a >= 6 for a, b in st))

    def test_bit_identical_two_processes(self):
        """the tiny fixtures have 2 layers -> 2 stages; 3 stages are checked on the real model below"""
        ids = [3, 17, 200, 45, 9, 31, 0, 77, 12, 30, 5, 6]
        for name in ("olmoe", "qwen2", "olmo"):
            ref = single(self.m[name], ids, 8)
            c = VC.Cluster(self.m[name], self.lang(name), 2, max_t=16, max_seq=64, root=self.tmp, thread_env=ENV1)
            self.assertEqual(c.stages, [(0, 1), (1, 2)])
            got = [c.step(ids[:8], 0)] + [c.step([t], 8 + i) for i, t in enumerate(ids[8:])]
            for x, y in zip(ref, got):
                self.assertTrue(np.array_equal(x.reshape(-1), y.reshape(-1)), name)
            st = c.stats()
            self.assertTrue(all(s["device_side"]["requests"] == 5 for s in st))
            self.assertGreater(st[0]["host_side"]["bytes_from"], 0)
            c.close()

    def test_failure_recovery(self):
        name = "olmoe"
        ids = [3, 17, 200, 45, 9, 31]
        c = VC.Cluster(self.m[name], self.lang(name), 2, max_t=16, max_seq=64, root=self.tmp, thread_env=ENV1)
        ref = c.generate(ids, 10)
        # kill the second device in the middle of a generation: detected, restarted, KV rebuilt, same tokens
        c.reset()
        logits = c.step(ids, 0)
        out = []
        for i in range(10):
            t = int(np.argmax(logits[-1]))
            out.append(t)
            if i == 4:
                os.kill(c.devs[1].proc.pid, signal.SIGKILL)
                c.devs[1].proc.wait()
            if len(out) == 10:
                break
            logits = c._step_retry([t], c.pos, 1)
        self.assertEqual(out, ref)
        self.assertEqual(c.devs[1].st["restarts"], 1)
        self.assertGreaterEqual(c.devs[1].st["failures"], 1)
        # a device that stays dead: the error surfaces (no silent result)
        c.recover()
        os.kill(c.devs[0].proc.pid, signal.SIGKILL)
        c.devs[0].proc.wait()
        with self.assertRaises(VC.DeviceError):
            c.step([1], c.pos)
        c.close()

    def test_device_root_confinement(self):
        c = VC.Cluster(self.m["qwen2"], self.lang("qwen2"), 1, max_t=8, max_seq=32, root=self.tmp, thread_env=ENV1)
        with self.assertRaises(VC.DeviceError):
            c.devs[0].call(dict(cmd="load", vzm="/etc/passwd", lang=self.lang("qwen2"), a=0, b=1, first=True, last=True,
                                max_t=8, max_seq=32))
        with self.assertRaises(VC.DeviceError):          # program source outside lang/ and the root
            c.devs[0].call(dict(cmd="load", vzm=self.m["qwen2"], lang="/etc/hostname", a=0, b=1, first=True, last=True,
                                max_t=8, max_seq=32))
        c.close()

    def test_http_frontend(self):
        c = VC.Cluster(self.m["qwen2"], self.lang("qwen2"), 2, max_t=16, max_seq=64, root=self.tmp, thread_env=ENV1)
        ref = c.generate([5, 6, 7, 8], 6)
        srv = VC.serve_http(c, 0)
        import threading
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        port = srv.server_address[1]
        req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=json.dumps(dict(tokens=[5, 6, 7, 8], n_new=6)).encode(),
                                     headers={"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=60).read())
        self.assertEqual(r["tokens"], ref)
        h = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=30).read())
        self.assertEqual(len(h["devices"]), 2)
        self.assertIn("not VOID hardware", h["devices"][0]["kind"])
        mt = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30).read())
        self.assertGreater(mt["devices"][1]["device_side"]["requests"], 0)
        bad = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=b'{"tokens":[]}')
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad, timeout=30)
        self.assertEqual(e.exception.code, 400)
        srv.shutdown()
        c.close()

    @unittest.skipUnless(os.path.exists(QWEN), "BLOCKED: real Qwen2.5-0.5B VZM not present")
    def test_real_qwen_three_processes(self):
        ids = np.load("/home/user/models/data/qwen_eval.npy")[:40].tolist()
        ref = single(QWEN, ids, 32)
        c = VC.Cluster(QWEN, self.lang("qwen2"), 3, max_t=64, max_seq=64, root="/home/user", thread_env={"OMP_NUM_THREADS": "2"})
        got = [c.step(ids[:32], 0)] + [c.step([t], 32 + i) for i, t in enumerate(ids[32:])]
        for a, b in zip(ref, got):
            self.assertTrue(np.array_equal(a.reshape(-1), b.reshape(-1)))
        c.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
