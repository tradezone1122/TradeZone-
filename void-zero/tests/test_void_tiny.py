#!/usr/bin/env python3
"""Phase 15: synthetic fixtures for the VOID toolchain. Tiny random Qwen2 / OLMoE / OLMo checkpoints (the generators
of tests/test_vz.py) are converted to VZM, the REAL programs lang/qwen2.void, lang/olmoe.void, lang/olmo.void are
compiled against them, and the VOID runtime must reproduce the engine bit for bit (RAM and streaming, prefill and
decode). These run without the large model files; they do NOT replace the full-model acceptance tests.

    python3 tests/test_void_tiny.py
"""
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import vz_import as I  # noqa: E402
import vz_lib  # noqa: E402
from test_vz import write_tiny_olmo, write_tiny_olmoe, write_tiny_qwen2  # noqa: E402
from voidc.voidc import compile_source  # noqa: E402

FIXTURES = {"qwen2": (write_tiny_qwen2, "qwen2", None), "olmoe": (write_tiny_olmoe, "olmoe", "olmoe"),
            "olmo": (write_tiny_olmo, "olmo", None)}


class TestVoidTiny(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="voidtiny_")
        cls.models = {}
        for name, (writer, prog, entry) in FIXTURES.items():
            d = os.path.join(cls.tmp, name)
            os.makedirs(d)
            writer(d)
            for q in ("f32", "q4"):
                vzm = os.path.join(d, f"{name}-{q}.vzm")
                I.build(d, vzm, q, verify=False)
                out = os.path.join(d, f"{name}-{q}.vzx")
                compile_source(open(os.path.join(ROOT, "lang", prog + ".void")).read(), out, entry=entry, model_override=vzm)
                cls.models[(name, q)] = (vzm, out)

    def check(self, name, q, stream):
        vzm, vzx = self.models[(name, q)]
        ids = [3, 17, 200, 45, 9, 311, 0, 77, 12, 300, 5, 6, 7, 8]
        ref_m = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=32)
        ref = [ref_m.forward(ids[:10], 0, all_logits=True)] + [ref_m.forward([t], 10 + i) for i, t in enumerate(ids[10:])]
        ref_m.close()
        if stream:
            m = vz_lib.Model(vzm, mode=vz_lib.MODE_STREAM, max_seq=32, io_threads=2, ring=2, lazy=True)
            L = m.h.n_layers
            m.set_plan([0] * L, [m.h.top_k] * L if m.h.n_experts else None, True)
            m.preload()
        else:
            m = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=32)
        rt = vz_lib.Runtime(vzx, m, max_t=16, max_seq=32)
        got = [rt.run(ids[:10], pos=0, out_all=True)] + [rt.run([t], pos=10 + i)[0] for i, t in enumerate(ids[10:])]
        rt.close()
        m.close()
        for a, b in zip(ref, got):
            self.assertTrue(np.array_equal(a, b), f"{name} {q} stream={stream}")

    def test_all_fixtures(self):
        for (name, q) in self.models:
            for stream in (False, True):
                with self.subTest(model=name, quant=q, stream=stream):
                    self.check(name, q, stream)


if __name__ == "__main__":
    unittest.main(verbosity=2)
