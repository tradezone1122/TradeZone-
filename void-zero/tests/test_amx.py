#!/usr/bin/env python3
"""Phase 16: optional AMX-INT8 matmul path (VZ_AMX=1). Not the Exact-Mode reference: it must be deterministic
(independent of the thread count), as accurate as the reference against an float64 evaluation of the same quantised
arithmetic, unused for T < 16 (decode keeps the reference bits) and OFF by default. Each case runs in a child process
because the AMX choice is made once per process. SKIPPED (not PASS) on CPUs/kernels without AMX.

    python3 tests/test_amx.py
"""
import json
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VZM = "/home/user/models/vzm/olmoe-1b-7b-q4.vzm"
CHILD = r'''
import sys, json, ctypes as C, hashlib, numpy as np
sys.path.insert(0, "tools"); import vz_lib, vz_import
V = sys.argv[1]; T = int(sys.argv[2]); name = sys.argv[3]
meta, ents = vz_import.read_vzm(V); e = {x["name"]: x for x in ents}[name]
mm = np.memmap(V, dtype=np.uint8, mode="r"); b = bytes(mm[e["offset"]:e["offset"] + e["nbytes"]]); M, K = e["shape"]
X = np.random.default_rng(9).standard_normal((T, K)).astype(np.float32); Y = np.zeros((T, M), np.float32)
fp = lambda a: a.ctypes.data_as(C.POINTER(C.c_float))
vz_lib.lib().vz_matmul_blob(e["dtype"], b, M, K, fp(X), T, fp(Y))
W = vz_import.dequant(b, e["dtype"], e["shape"]).astype(np.float64)
G = X.reshape(T, -1, 64); mx = np.abs(G).max(2, keepdims=True); s = np.where(mx > 0, (mx / np.float32(127)).astype(np.float32), 1)
xh = (np.rint(G * (1 / s)) * np.where(mx > 0, s, 0)).reshape(T, -1).astype(np.float64)
ref = xh @ W.T
print(json.dumps(dict(amx=vz_lib.lib().vz_amx_active(), hash=hashlib.blake2b(Y.tobytes(), digest_size=12).hexdigest(),
                      err=float(np.abs(Y - ref).max() / np.abs(ref).max()))))
'''


def child(T, name="blk.2.wq", amx=1, threads=4):
    env = dict(os.environ, VZ_AMX=str(amx), OMP_NUM_THREADS=str(threads))
    if amx is None:
        env.pop("VZ_AMX", None)
    p = subprocess.run([sys.executable, "-c", CHILD, VZM, str(T), name], cwd=ROOT, env=env, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-1500:])
    return json.loads(p.stdout.strip().splitlines()[-1])


def amx_available():
    try:
        return os.path.exists(VZM) and child(16)["amx"] == 1
    except Exception:                                       # noqa: BLE001
        return False


@unittest.skipUnless(amx_available(), "AMX-INT8 not available on this CPU/kernel (or model missing)")
class TestAMX(unittest.TestCase):
    def test_accuracy_like_reference(self):
        for name in ("blk.2.wq", "blk.4.exp.9.w_down", "lm_head"):
            for T in (16, 45, 128):
                a, r = child(T, name, 1), child(T, name, 0)
                self.assertLess(a["err"], 5e-6, (name, T))
                self.assertLess(a["err"], 3 * max(r["err"], 1e-7), (name, T))

    def test_deterministic_across_threads(self):
        h = {child(64, "blk.2.wq", 1, th)["hash"] for th in (1, 2, 4)}
        self.assertEqual(len(h), 1)

    def test_not_used_below_16_tokens_and_off_by_default(self):
        self.assertEqual(child(15, "blk.2.wq", 1)["hash"], child(15, "blk.2.wq", 0)["hash"])
        self.assertEqual(child(64, "blk.2.wq", None)["hash"], child(64, "blk.2.wq", 0)["hash"])
        self.assertEqual(child(64, "blk.2.wq", None)["amx"], 0)
        self.assertNotEqual(child(64, "blk.2.wq", 1)["hash"], child(64, "blk.2.wq", 0)["hash"])   # documented: not exact


if __name__ == "__main__":
    unittest.main(verbosity=2)
