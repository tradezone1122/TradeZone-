#!/usr/bin/env python3
"""C3 DFT: full-scan insertion (tools/vz_scan_insert.py) - the flow works and its checks can fail.

  * vz_task_pull and vz_fmul_pipe (async reset kept): chain length == flip-flops, shift test without a mismatch,
    functional equivalence with scan_en = 0 (constant propagation + Yosys equiv_* with internal-name matching),
    one scan mux per flip-flop;
  * mutation "swap" (first mux inputs swapped: scan path in functional mode) -> equivalence FAILS;
  * mutation "break" (chain cut in the middle)                               -> shift test FAILS.
Labels: SYNTH-EST (generic cells) / FORMAL / HDL-SIM. Larger blocks: results/a_items/dft_scan.json.
"""
import json
import os
import shutil
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "vz_scan_insert.py")


def run(src, top, mutate=""):
    env = dict(os.environ, VZ_SCAN_MUTATE=mutate)
    p = subprocess.run([sys.executable, TOOL, os.path.join(ROOT, "rtl", src), "--top", top], capture_output=True,
                       text=True, env=env, timeout=3000)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    assert line, p.stdout[-2000:] + p.stderr[-2000:]
    return p.returncode, json.loads(line[-1])


@unittest.skipUnless(shutil.which("yosys") and shutil.which("iverilog"), "yosys / iverilog missing")
class TestScan(unittest.TestCase):
    def test_insert_and_verify(self):
        for src, top in (("vz_task_pull.sv", "vz_task_pull"), ("vz_fmul_pipe.sv", "vz_fmul_pipe")):
            rc, r = run(src, top)
            self.assertEqual(rc, 0, r)
            self.assertGreater(r["flip_flops"], 0)
            self.assertEqual(r["chain_length"], r["flip_flops"])
            self.assertEqual(r["shift_mismatches"], 0)
            self.assertTrue(r["functional_equivalent_with_scan_en_0"])
            self.assertEqual(r["scan_mux_cells"], r["flip_flops"])

    def test_mutations_are_caught(self):
        rc, r = run("vz_task_pull.sv", "vz_task_pull", "swap")
        self.assertNotEqual(rc, 0)
        self.assertFalse(r["functional_equivalent_with_scan_en_0"])
        rc, r = run("vz_task_pull.sv", "vz_task_pull", "break")
        self.assertNotEqual(rc, 0)
        self.assertGreater(r["shift_mismatches"], 0)


if __name__ == "__main__":
    unittest.main()
