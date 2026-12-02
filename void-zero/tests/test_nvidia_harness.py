#!/usr/bin/env python3
"""Phase 13: the NVIDIA harness must refuse to produce numbers unless every precondition holds. Uses fake
`nvidia-smi` executables (synthetic fixtures) to exercise the preflight paths; the tokenizer check uses the real GGUF
and HF tokenizers. No GPU is needed (and none exists here).

    python3 tests/test_nvidia_harness.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
TOOL = os.path.join(ROOT, "tools", "vz_nvidia_bench.py")
GGUF = "/home/user/models/gguf/olmoe-1b-7b-0924-q4_0.gguf"

FAKE_OK = """#!/bin/sh
case "$*" in
  *-L*) echo "GPU 0: NVIDIA FAKE-TEST (UUID: GPU-0000)";;
  *--query-gpu*) echo "FAKE GPU, 81920, 100, 700.00, 999.99, 2619, 00000000:01:00.0";;
  *) echo "| NVIDIA-SMI 999.99   Driver Version: 999.99   CUDA Version: 99.9 |";;
esac
"""
FAKE_BROKEN = "#!/bin/sh\necho 'NVIDIA-SMI has failed because it could not communicate with the NVIDIA driver.' >&2\nexit 9\n"


class TestHarnessPreflight(unittest.TestCase):
    def run_tool(self, fake=None, models=("olmoe", "olmo", "qwen")):
        d = tempfile.mkdtemp(prefix="fake_smi_")
        if fake:
            p = os.path.join(d, "nvidia-smi")
            open(p, "w").write(fake)
            os.chmod(p, 0o755)
        out = os.path.join(d, "r.json")
        env = dict(os.environ, PATH=d + ":/usr/local/bin:/usr/bin:/bin")
        p = subprocess.run([sys.executable, TOOL, "--out", out, "--runs", "1", "--models", *models], env=env,
                           capture_output=True, text=True, timeout=600)
        self.assertEqual(p.returncode, 0, p.stderr[-1500:])
        return json.load(open(out))

    def no_numbers(self, r):
        for m in r["models"].values():
            self.assertNotEqual(m["status"], "MEASURED")
            self.assertNotIn("warm", m)

    def test_no_driver(self):
        r = self.run_tool(None)
        self.assertEqual(r["status"], "BLOCKED")
        self.assertIn("gpu_present", r["reason"])
        self.no_numbers(r)

    def test_broken_driver(self):
        r = self.run_tool(FAKE_BROKEN)
        self.assertEqual(r["status"], "BLOCKED")
        self.assertFalse(r["preflight_system"][0]["ok"])
        self.no_numbers(r)

    def test_driver_answers_but_no_cuda_or_cuda_build(self):
        r = self.run_tool(FAKE_OK)
        names = {c["check"]: c["ok"] for c in r["preflight_system"]}
        self.assertTrue(names["gpu_present"])
        self.assertTrue(names["driver_functional"])
        self.assertFalse(names["cuda_available"] and names["llama_cuda_build"])    # this machine: no libcuda, CPU build
        self.assertEqual(r["status"], "BLOCKED")
        self.no_numbers(r)

    def test_missing_models_blocked_per_model(self):
        r = self.run_tool(None)
        for name in ("olmo", "qwen"):
            m = r["models"][name]
            self.assertEqual(m["status"], "BLOCKED")
            self.assertIn("precision", m)
        self.assertFalse(r["models"]["qwen"]["preflight"][0]["ok"])               # no Qwen GGUF on this machine

    @unittest.skipUnless(os.path.exists(GGUF), "OLMoE GGUF not available")
    def test_tokenizer_compatibility_check(self):
        import vz_nvidia_bench as H
        ok, _ = H.tokenizer_match(GGUF, "/home/user/models/OLMoE-1B-7B")
        self.assertTrue(ok)
        bad, detail = H.tokenizer_match(GGUF, "/home/user/models/Qwen2.5-0.5B")    # different tokenizer must be refused
        self.assertFalse(bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
