#!/usr/bin/env python3
"""H1.7 recalibration workflow (tools/void_sim/recalibrate_fpga.py). No real board exists here, so:
  * DRY RUN on REAL HDL-simulation cycle counts of rtl/vz_tile.sv (tools/vz_hdl.py random): the fit reproduces the
    simulated cycles and the verdict is DRY_RUN_NOT_HARDWARE (never a measured preset);
  * the acceptance logic on clearly synthetic inputs (labelled in the test): consistent -> ACCEPTED, inconsistent ->
    MODEL_CHANGE_NEEDED. These synthetic numbers are test fixtures, not measurements.

    python3 tests/test_h1_recal.py
"""
import json
import os
import shutil
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "void_sim"))
import recalibrate_fpga as R  # noqa: E402


class TestRecal(unittest.TestCase):
    @unittest.skipUnless(shutil.which("iverilog"), "BLOCKED: Icarus Verilog not installed")
    def test_dry_run_on_hdl_simulation(self):
        pts = []
        for rows, groups in ((16, 8), (40, 16), (64, 30)):
            p = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "vz_hdl.py"), "random", "--rows", str(rows),
                                "--groups", str(groups), "--seed", "1"], capture_output=True, text=True, timeout=1800)
            r = json.loads([ln for ln in p.stdout.splitlines() if ln.startswith("{")][-1])
            pts.append(dict(rows=rows, groups=groups, cycles=int(r["sim_cycles"])))
        res = R.recalibrate(dict(source="hdl_simulation", board="none (Icarus)", clock_mhz=250, lanes=4, qmv=pts))
        self.assertEqual(res["verdict"], "DRY_RUN_NOT_HARDWARE")
        self.assertTrue(res["preset"]["name"].startswith("dry-run"))
        self.assertLess(res["fit"]["max_rel_error"], 0.05)
        self.assertAlmostEqual(res["fit"]["cycles_per_block_group"], 1.0, delta=0.05)   # one group per cycle per lane

    def test_acceptance_logic_synthetic(self):
        good = dict(source="hardware", board="SYNTHETIC FIXTURE", clock_mhz=200, lanes=4,
                    qmv=[dict(rows=r, groups=g, cycles=30 + 2 * -(-r // 4) * g) for r, g in ((16, 8), (64, 32), (128, 32))],
                    dma=[dict(bytes=8e6, seconds=0.01)])
        r = R.recalibrate(good)
        self.assertEqual(r["verdict"], "ACCEPTED")
        self.assertAlmostEqual(r["fit"]["cycles_per_block_group"], 2.0, places=6)
        self.assertAlmostEqual(r["preset"]["dma_bytes_per_cycle"], 4.0, places=6)
        bad = dict(good, qmv=[dict(rows=16, groups=8, cycles=100), dict(rows=64, groups=32, cycles=200),
                              dict(rows=128, groups=32, cycles=5000)])
        self.assertEqual(R.recalibrate(bad)["verdict"], "MODEL_CHANGE_NEEDED")
        with self.assertRaises(ValueError):
            R.recalibrate(dict(good, qmv=good["qmv"][:1]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
