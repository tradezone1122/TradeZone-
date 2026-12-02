#!/usr/bin/env python3
"""H1.5: static checks of the FPGA flow templates (fpga/). No vendor tool is run; nothing here is a timing or
bitstream result (that acceptance test is BLOCKED on a board: tools/run_tests.py BLOCKED list).

    python3 tests/test_fpga_flow.py
"""
import json
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestFpgaFlow(unittest.TestCase):
    def test_templates_consistent(self):
        p = subprocess.run([sys.executable, os.path.join(ROOT, "fpga", "check_templates.py")], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = json.loads(p.stdout)
        self.assertEqual(r["missing"], [])
        self.assertIn("ACLK_PERIOD_NS", r["placeholders"])
        self.assertIn("TEMPLATES ONLY", r["status"])

    def test_sources_cover_wrapper_hierarchy(self):
        srcs = [ln.strip() for ln in open(os.path.join(ROOT, "fpga", "sources.f")) if ln.strip()]
        self.assertEqual(srcs[-1], "vz_axi_tile.sv")
        for f in srcs:
            self.assertTrue(f.startswith("vz_") and f.endswith(".sv"), f)

    def test_no_result_claims_in_templates(self):
        for d, _, fs in os.walk(os.path.join(ROOT, "fpga")):
            for f in fs:
                if f.endswith(".template") or f == "README.md":
                    t = open(os.path.join(d, f)).read()
                    self.assertTrue("NEVER RUN" in t or "NOT VALIDATED" in t or "TEMPLATES ONLY" in t, f)


if __name__ == "__main__":
    unittest.main(verbosity=1)
