#!/usr/bin/env python3
"""Phase 10D: the parallel element-wise / row-wise instructions and the expert-parallel threshold must not change a
single bit: the same program gives identical logits with 1, 2 or 4 threads and with VZ_RT_PAR_T=1/16/128, and they
equal the existing engine's.

    python3 tests/test_void_parallel.py
"""
import hashlib
import json
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHILD = r'''
import sys, hashlib, json, numpy as np
sys.path.insert(0, "tools"); import vz_lib
from voidc.voidc import compile_source
vzm, prog, entry, data, out = sys.argv[1:6]
compile_source(open(f"lang/{prog}.void").read(), out, entry=entry or None, model_override=vzm)
ids = np.load(data)[:110].tolist()
m = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=160)
rt = vz_lib.Runtime(out, m, max_t=128, max_seq=160)
rt.set_backend("cpu", None, True)
h = hashlib.blake2b(digest_size=16)
h.update(rt.run(ids[:100], pos=0, out_all=True).tobytes())
for i, t in enumerate(ids[100:110]): h.update(rt.run([t], pos=100 + i).tobytes())
e = hashlib.blake2b(digest_size=16)
e.update(m.forward(ids[:100], 0, all_logits=True).tobytes())
for i, t in enumerate(ids[100:110]): e.update(m.forward([t], 100 + i).tobytes())
print(json.dumps([h.hexdigest(), e.hexdigest()]))
'''
CASES = [("/home/user/models/vzm/qwen2.5-0.5b-q4.vzm", "qwen2", "", "/home/user/models/data/qwen_eval.npy"),
         ("/home/user/models/vzm/olmoe-1b-7b-q4.vzm", "olmoe", "olmoe", "/home/user/models/data/olmoe_code_eval.npy")]


class TestDeterministicParallel(unittest.TestCase):
    def run_child(self, case, threads, par_t):
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), VZ_RT_PAR_T=str(par_t))
        out = f"/tmp/vzpar_{case[1]}_{threads}_{par_t}.vzx"
        p = subprocess.run([sys.executable, "-c", CHILD, case[0], case[1], case[2], case[3], out], cwd=ROOT, env=env,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr[-1500:])
        return json.loads(p.stdout.strip().splitlines()[-1])

    def test_thread_counts_and_thresholds(self):
        for case in CASES:
            if not os.path.exists(case[0]):
                continue
            seen = set()
            for threads, par_t in ((1, 16), (2, 128), (4, 1), (4, 16), (4, 128)):
                void, engine = self.run_child(case, threads, par_t)
                self.assertEqual(void, engine, f"{case[1]} threads={threads} par_t={par_t}")
                seen.add(void)
            self.assertEqual(len(seen), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
