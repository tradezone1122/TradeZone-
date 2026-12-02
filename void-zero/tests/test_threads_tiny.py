#!/usr/bin/env python3
"""S8: the engine's explicit thread concurrency on synthetic fixtures (small enough for a ThreadSanitizer run,
scripts/tsan_check.sh; also part of the normal regression).

* stream mode with I/O worker threads and a small expert cache + pre-gating prefetch workers (tiny OLMoE):
  logits identical to RAM mode, and the byte counters shared by the workers are consistent;
* statistics read from another Python thread while the engine runs (reader vs worker counters);
* the FPGA MOCK device driven from several threads at once (device mutex).

    python3 tests/test_threads_tiny.py
"""
import os
import sys
import tempfile
import threading
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import vz_import as I  # noqa: E402
import vz_lib  # noqa: E402
from test_vz import write_tiny_olmoe  # noqa: E402


class TestThreadsTiny(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="vzthr_")
        write_tiny_olmoe(cls.tmp)
        cls.vzm = os.path.join(cls.tmp, "olmoe-q4.vzm")
        I.build(cls.tmp, cls.vzm, "q4", verify=False)
        cls.ids = [3, 17, 200, 45, 9, 311, 0, 77, 12, 300, 5, 6, 7, 8, 99, 100]
        r = vz_lib.Model(cls.vzm, mode=vz_lib.MODE_RAM, max_seq=64)
        cls.ref = cls.run_seq(r)
        r.close()

    @classmethod
    def run_seq(cls, m):
        out = [m.forward(cls.ids[:6], 0)]
        for i, t in enumerate(cls.ids[6:]):
            out.append(m.forward([t], 6 + i))
        return out

    def stream_run(self, dense_resident, prefetch):
        m = vz_lib.Model(self.vzm, mode=vz_lib.MODE_STREAM, max_seq=64, io_threads=3, ring=2, lazy=True)
        L, E = m.h.n_layers, m.h.n_experts
        m.set_plan([dense_resident] * L, [max(2, E // 2)] * L, True)
        m.preload()
        if prefetch:
            m.set_prefetch(1, lookahead=1, topn=4, threads=3)
        stop, reads = threading.Event(), []

        def reader():                                             # statistics read concurrently with the workers
            while not stop.is_set():
                reads.append(m.stats())

        th = threading.Thread(target=reader)
        th.start()
        try:
            got = self.run_seq(m)
        finally:
            stop.set()
            th.join()
        st = m.stats()
        m.close()
        for a, b in zip(self.ref, got):
            self.assertTrue(np.array_equal(a, b))
        self.assertGreater(len(reads), 0)
        return st

    def test_stream_io_workers(self):
        st = self.stream_run(0, False)                            # dense layers streamed by the I/O worker threads
        self.assertGreater(st["dense_misses"], 0)
        self.assertGreater(st["layer_loads"], 0)

    def test_prefetch_workers(self):
        st = self.stream_run(1, True)                             # pre-gating needs the next router resident
        self.assertGreater(st["prefetch_issued"], 0)
        self.assertGreater(st["prefetch_bytes"], 0)

    def test_fpga_mock_concurrent_callers(self):
        import ctypes as C
        dev = vz_lib.FpgaDevice("mock")
        rng = np.random.default_rng(1)
        lib = C.CDLL(vz_lib.LIB_PATH)
        M, K = 64, 256
        w = rng.standard_normal((M, K)).astype(np.float32)
        blob = I.quant_q4(w)[0]
        lib.vz_tensor_from_blob.argtypes = [C.c_void_p, C.c_int, C.c_char_p, C.c_int, C.c_int]
        lib.vz_fdev_qmv.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_float), C.POINTER(C.c_float), C.c_int]
        tbuf = C.create_string_buffer(64)
        keep = C.create_string_buffer(blob, len(blob))
        self.assertEqual(lib.vz_tensor_from_blob(tbuf, 2, keep, M, K), 0)
        x = rng.standard_normal(K).astype(np.float32)
        outs, errs = [np.zeros(M, np.float32) for _ in range(6)], []

        def work(i):
            for _ in range(5):
                rc = lib.vz_fdev_qmv(dev.ptr, tbuf, x.ctypes.data_as(C.POINTER(C.c_float)),
                                     outs[i].ctypes.data_as(C.POINTER(C.c_float)), 5000)
                if rc:
                    errs.append(rc)

        ths = [threading.Thread(target=work, args=(i,)) for i in range(6)]
        [t.start() for t in ths]
        [t.join() for t in ths]
        dev.close()
        self.assertEqual(errs, [])
        for o in outs[1:]:
            self.assertTrue(np.array_equal(o, outs[0]))


if __name__ == "__main__":
    unittest.main(verbosity=1)
