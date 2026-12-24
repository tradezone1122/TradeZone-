"""Loader read errors are reported, never turned into silently wrong weights (L1).

Before this fix three loader paths ignored a failed read: the RAM-mode whole-file read, load_region (globals in
stream mode) and read_small (embedding rows read from disk). The engine then ran on whatever the buffer held."""
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, HERE)
import vz_lib as V  # noqa: E402
from test_model_import import write_tiny  # noqa: E402


class LoaderErrors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="vz_l1_")
        d = write_tiny(os.path.join(cls.tmp, "m"), cfg={"tie_word_embeddings": False}, seed=3)
        cls.vzm = os.path.join(cls.tmp, "m.vzm")
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "vz_import.py"), d, cls.vzm, "--wtype", "q8"],
                       check=True, capture_output=True)
        m = V.Model(cls.vzm, max_seq=64)
        cls.ref = m.forward([5, 6, 7, 8], 0)
        m.close()

    @classmethod
    def tearDownClass(cls):
        V.Model.inject_fault(1, 0)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def tearDown(self):
        V.Model.inject_fault(1, 0)

    def test_ram_mode_read_failure_refuses_to_open(self):
        V.Model.inject_fault(1, 10 ** 6)
        with self.assertRaises(RuntimeError):
            V.Model(self.vzm, mode=V.MODE_RAM, max_seq=64)

    def test_stream_mode_global_read_failure_refuses_to_open(self):
        V.Model.inject_fault(1, 10 ** 6)
        with self.assertRaises(RuntimeError):
            V.Model(self.vzm, mode=V.MODE_STREAM, max_seq=64)

    def test_lazy_embedding_read_failure_is_an_error_then_recovers(self):
        m = V.Model(self.vzm, mode=V.MODE_STREAM, max_seq=64, lazy=True)
        try:
            np.testing.assert_array_equal(m.forward([5, 6, 7, 8], 0), self.ref)
            m.forward([9], 4)
            time.sleep(0.5)                       # ring buffers full: the next read is the embedding row
            V.Model.inject_fault(1, 3)            # exactly one read fails (3 attempts)
            with self.assertRaises(RuntimeError) as cm:
                m.forward([5, 6, 7, 8], 0)
            self.assertIn("embedding", str(cm.exception))
            V.Model.inject_fault(1, 0)
            np.testing.assert_array_equal(m.forward([5, 6, 7, 8], 0), self.ref)   # same step again: correct
        finally:
            m.close()


if __name__ == "__main__":
    unittest.main()
