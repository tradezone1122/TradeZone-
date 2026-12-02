#!/usr/bin/env python3
"""Phase 10A: dense models written in VOID LANG — OLMo-1B (lang/olmo.void) and Qwen2.5-0.5B (lang/qwen2.void),
compiled by voidc, executed by the VOID ISA runtime, compared with the existing engine (vz_llm, RAM mode):
compilation and metadata validation, logits (prefill, chunked prefill, decode), perplexity, greedy generation,
sampling, memory, failure recovery. Both quantised (Q4 / mixed Q4+Q8) and F32 files are covered.

    python3 tests/test_void_dense.py
"""
import ctypes as C
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_lib  # noqa: E402
from voidc.lexer import CompileError  # noqa: E402
from voidc.voidc import compile_source  # noqa: E402

M = "/home/user/models/vzm/"
D = "/home/user/models/data/"
CASES = {  # name: (program, model file, token file)
    "olmo_q4mix": ("olmo", "olmo-1b-q4mix.vzm", "olmoe_en_wiki_eval.npy"),
    "olmo_f32": ("olmo", "olmo-1b-f32.vzm", "olmoe_code_eval.npy"),
    "qwen_q4": ("qwen2", "qwen2.5-0.5b-q4.vzm", "qwen_eval.npy"),
    "qwen_q4mix": ("qwen2", "qwen2.5-0.5b-q4mix.vzm", "qwen_eval.npy"),
}
PPL = {"olmo": "olmoe_ppl1024.npy", "qwen2": "qwen_ppl1024.npy"}


def nll(logits, targets):
    lg = logits.astype(np.float64)
    mx = lg.max(1, keepdims=True)
    return float((np.log(np.exp(lg - mx).sum(1)) + mx[:, 0] - lg[np.arange(len(targets)), targets]).sum())


@unittest.skipUnless(all(os.path.exists(M + c[1]) for c in CASES.values()), "dense models not available")
class TestVoidDense(unittest.TestCase):
    tmp = tempfile.mkdtemp(prefix="voiddense_")

    def setup(self, case, max_seq=320):
        prog, vzm, data = CASES[case]
        out = os.path.join(self.tmp, case + ".vzx")
        _, meta, _ = compile_source(open(os.path.join(ROOT, "lang", prog + ".void")).read(), out, model_override=M + vzm)
        m = vz_lib.Model(M + vzm, mode=vz_lib.MODE_RAM, max_seq=max_seq)
        rt = vz_lib.Runtime(out, m, max_t=128, max_seq=max_seq)
        self.addCleanup(m.close)
        self.addCleanup(rt.close)
        return m, rt, np.load(D + data).tolist(), meta

    def test_compile_reports_and_mixed_dtypes(self):
        for case in CASES:
            prog, vzm, _ = CASES[case]
            _, meta, irt = compile_source(open(os.path.join(ROOT, "lang", prog + ".void")).read(),
                                          os.path.join(self.tmp, "c_" + case + ".vzx"), model_override=M + vzm)
            self.assertTrue(meta["exact"])
            self.assertEqual(meta["report"]["fuse"]["matmul_out"], 1)
            self.assertGreaterEqual(meta["report"]["fuse"]["silu_mul"], 16)
        # metadata validation: the Qwen program does not fit the OLMo model (names/shapes are checked)
        with self.assertRaises(CompileError):
            compile_source(open(os.path.join(ROOT, "lang", "qwen2.void")).read(), os.path.join(self.tmp, "x.vzx"),
                           model_override=M + "olmo-1b-q4mix.vzm")

    def test_logits_prefill_chunks_decode(self):
        for case in CASES:
            m, rt, ids, _ = self.setup(case, max_seq=96)
            for par in (False, True):
                rt.set_backend("cpu", None, par)
                ref = [m.forward(ids[:24], 0, all_logits=True), m.forward(ids[24:31], 24, all_logits=True)]
                got = [rt.run(ids[:24], pos=0, out_all=True), rt.run(ids[24:31], pos=24, out_all=True)]
                for i, t in enumerate(ids[31:43]):
                    ref.append(m.forward([t], 31 + i))
                    got.append(rt.run([t], pos=31 + i)[0])
                for j, (a, b) in enumerate(zip(ref, got)):
                    self.assertTrue(np.array_equal(a, b), f"{case} par={par} step {j}")

    def test_perplexity_identical(self):
        for case in ("olmo_q4mix", "qwen_q4"):
            m, rt, _, _ = self.setup(case)
            ids = np.load(D + PPL[CASES[case][0]])[:385].tolist()
            a = b = 0.0
            for s in range(0, 384, 128):
                w = ids[s:s + 129][:128]
                a += nll(m.forward(w, 0, all_logits=True)[:-1], np.array(w[1:]))
                b += nll(rt.run(w, pos=0, out_all=True)[:-1], np.array(w[1:]))
            self.assertEqual(a, b, case)
            self.assertLess(np.exp(a / (3 * 127)), 60, case)

    def test_greedy_and_sampling_identical(self):
        for case in ("olmo_q4mix", "qwen_q4mix"):
            m, rt, ids, _ = self.setup(case)

            def gen(step, temperature):
                rng = C.c_uint64(1234)
                out, lg = [], step(ids[:20], 0)
                for i in range(24):
                    t = int(np.argmax(lg)) if temperature == 0 else m.sample(lg, temperature, 0.9, rng)
                    out.append(t)
                    lg = step([t], 20 + i)
                return out
            for temp in (0.0, 0.8):
                a = gen(lambda tk, pos: m.forward(tk, pos), temp)
                b = gen(lambda tk, pos: rt.run(tk, pos=pos)[0], temp)
                self.assertEqual(a, b, f"{case} temperature {temp}")

    def test_memory_accounting(self):
        for case in ("olmo_q4mix", "qwen_q4"):
            m, rt, ids, _ = self.setup(case, max_seq=256)
            rt.run(ids[:8], pos=0)
            st, h = rt.stats(), m.h
            kvd = h.n_kv * h.head_dim
            self.assertEqual(st["kv_bytes"], h.n_layers * 2 * 256 * kvd * 4)
            self.assertLess(st["register_bytes"], 128 << 20)

    def test_failure_recovery(self):
        m, rt, ids, _ = self.setup("qwen_q4", max_seq=64)
        ref = m.forward(ids[:12], 0)
        with self.assertRaises(RuntimeError):
            rt.run([10 ** 8], pos=0)
        with self.assertRaises(RuntimeError):
            rt.run(ids[:12], pos=60)
        with self.assertRaises(RuntimeError):
            rt.run(ids[:12] * 20, pos=0)                    # more tokens than max_t
        self.assertTrue(np.array_equal(rt.run(ids[:12], pos=0)[0], ref))


if __name__ == "__main__":
    unittest.main(verbosity=2)
