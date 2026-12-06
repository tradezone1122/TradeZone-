"""VOID RESUME (directive f): execution checkpoint of tools/vz_kimi_real.py — interrupted + resumed == uninterrupted,
bit for bit, on a synthetic KDA layer with the real VOID kernels and a synthetic MLA / DSA cache; corrupt or foreign
checkpoints are refused; the commit is atomic (the previous checkpoint survives an interrupted save)."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from test_multitoken import make  # noqa: E402


def with_cache(m, seq=16):
    m.cache = {5: dict(c=np.zeros((seq, 8), np.float32), kr=np.zeros((seq, 4), np.float32),
                       kI=np.zeros((seq, 6), np.float32))}
    return m


def step(m, x, W):
    """one forward step: KDA layer + append rows to the synthetic MLA cache (what mla() does per position)"""
    y = m.kda(1, x, W)
    for t in range(x.shape[0]):
        for k, c in m.cache[5].items():
            c[m.pos + t] = float(m.pos + t) + np.arange(c.shape[1], dtype=np.float32) * x[t, 0]
    m.pos += x.shape[0]
    return y


class TestResume(unittest.TestCase):
    def test_interrupt_resume_identical(self):
        d = tempfile.mkdtemp()
        ck = os.path.join(d, "ck")
        mA, W, x = make()
        with_cache(mA)
        ya = [step(mA, x[t:t + 1], W) for t in range(4)]
        mB, _, _ = make()
        with_cache(mB)
        yb = [step(mB, x[t:t + 1], W) for t in range(2)]
        meta = mB.save_state(ck, meta=dict(generated_ids=[1, 2]))
        self.assertEqual(meta["pos"], 2)
        del mB                                                             # "power loss"
        mC, _, _ = make()
        with_cache(mC)
        mC.conv[1][...] = 7.0                                              # garbage that must be overwritten
        got = mC.load_state(ck)
        self.assertEqual(got["generated_ids"], [1, 2])
        self.assertEqual(mC.pos, 2)
        yb += [step(mC, x[t:t + 1], W) for t in range(2, 4)]
        for a, b in zip(ya, yb):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(mA.S[1], mC.S[1])
        np.testing.assert_array_equal(mA.conv[1], mC.conv[1])
        for k in mA.cache[5]:
            np.testing.assert_array_equal(mA.cache[5][k], mC.cache[5][k])

    def test_corrupt_and_mismatch_refused(self):
        d = tempfile.mkdtemp()
        ck = os.path.join(d, "ck")
        m, W, x = make()
        with_cache(m)
        step(m, x[:2], W)
        mj = m.save_state(ck)
        data = os.path.join(d, mj["file"])
        b = bytearray(open(data, "rb").read())
        b[len(b) // 2] ^= 0xFF
        open(data, "wb").write(bytes(b))
        m2, _, _ = make()
        with_cache(m2)
        with self.assertRaises(ValueError):
            m2.load_state(ck)
        m3, W, x = make()
        with_cache(m3)
        step(m3, x[:2], W)
        m3.save_state(ck)
        m4, _, _ = make()
        with_cache(m4, seq=1)                                              # max_seq too small
        with self.assertRaises(ValueError):
            m4.load_state(ck)
        m5, _, _ = make()                                                  # different layer set (no MLA cache)
        m5.cache = {}
        with self.assertRaises(ValueError):
            m5.load_state(ck)

    def test_atomic_commit(self):
        d = tempfile.mkdtemp()
        ck = os.path.join(d, "ck")
        m, W, x = make()
        with_cache(m)
        step(m, x[:1], W)
        m.save_state(ck, meta=dict(n=1))
        step(m, x[1:2], W)
        orig = os.replace

        def crash(src, dst):                                               # crash exactly at the commit
            if dst.endswith("ck.json"):
                raise OSError("power loss")
            return orig(src, dst)
        os.replace = crash
        try:
            with self.assertRaises(OSError):
                m.save_state(ck, meta=dict(n=2))
        finally:
            os.replace = orig
        r, _, _ = make()
        with_cache(r)
        self.assertEqual(r.load_state(ck)["n"], 1)                         # previous checkpoint still valid
        self.assertEqual(r.pos, 1)
        self.assertEqual(json.load(open(ck + ".json"))["pos"], 1)


if __name__ == "__main__":
    unittest.main()
