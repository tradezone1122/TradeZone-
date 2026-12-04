#!/usr/bin/env python3
"""Phase 17 RTL tests (HDL SIMULATION, not hardware). SKIPPED when iverilog / verilator are not installed.

* Verilator lint (-Wall) of the whole design: no warnings.
* vz_qmv_lane extreme values.
* vz_tile with random Q4 codes (incl. all-15 codes and all -127 activations) at several sizes / bank offsets:
  integer group dots bit-exact vs numpy; the 10 error / protocol checks of the testbench.
* vz_cluster (4 tiles on the ring NoC): rows striped over the tiles, all traffic through the NoC, bit-exact; unknown
  packet type and illegal command handled.
* Real OLMoE weights (when the model file exists): tile on blk.3.wq rows 0..31 and float epilogue vs the engine.
* Final audit: fp32 unit (rtl/vz_fp32.svh) bit-exact vs numpy (RNE + flush-to-zero); tile with the on-tile epilogue
  (EPI = 1) bit-exact vs tools/vz_hdl.epilogue_ref on random data (f16 subnormal scales, zero groups) and on real
  OLMoE weights, one fp32 value per row, error tests 10/10; Verilator lint of the EPI = 1 tile.
* H1.2: cluster with the epilogue (EPI = 1 / 2): metadata packets (types 7 / 8) through the ring, one fp32 RESULT per
  row, bit-exact; a metadata packet with a bad address (EPI) or to an EPI = 0 tile is dropped and counted.
* H1.3: AXI board wrapper (vz_axi_tile): ID/CAPS, SLVERR, IRQ + W1C, result stream tlast + backpressure, load stream
  back-pressure while busy, wrapper and tile errors, CLRERR, HOLD, reset during a QMV; lint with EPI = 0 and 2.
* H1.1: pipelined, row-interleaved epilogue (EPI = 2): the 3-stage adder is bit-identical to fp_add (tb_fp op 4);
  EPI = 2 results bit-identical to the same reference with random stalls (30 % of cycles) and a reset during a
  running QMV (errtests 12/12); cycles = ceil(ceil(rows/LANES)/3)*3*groups + 12; real OLMoE weights; lint EPI = 2.

    python3 tests/test_rtl.py
"""
import json
import os
import shutil
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RTL = os.path.join(ROOT, "rtl")
HDL = [sys.executable, os.path.join(ROOT, "tools", "vz_hdl.py")]
SRC = ["vz_qmv_lane.sv", "vz_mx_lane.sv", "vz_epi_lane.sv", "vz_fadd_pipe.sv", "vz_epi_prod.sv", "vz_epi_pipe.sv", "vz_tile.sv", "vz_noc_ring.sv", "vz_tile_node.sv", "vz_cluster.sv"]
TILE_SRC = SRC[:SRC.index("vz_tile.sv") + 1]          # the tile and the files it needs
OLMOE = "/home/user/models/vzm/olmoe-1b-7b-q4.vzm"


def hdl(*args):
    p = subprocess.run(HDL + list(args), capture_output=True, text=True, timeout=1800)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if not line:
        raise AssertionError(p.stdout[-1500:] + p.stderr[-1500:])
    return json.loads(line[-1])


@unittest.skipUnless(shutil.which("iverilog") and shutil.which("vvp"), "Icarus Verilog not installed")
class TestRTL(unittest.TestCase):
    @unittest.skipUnless(shutil.which("verilator"), "Verilator not installed")
    def test_lint_clean(self):
        for extra in (["--top-module", "vz_cluster"] + SRC, ["-GEPI=1", "--top-module", "vz_tile"] + TILE_SRC,
                      ["-GEPI=2", "--top-module", "vz_tile"] + TILE_SRC,
                      ["-GEPI=1", "--top-module", "vz_cluster"] + SRC,
                      ["-GEPI=2", "--top-module", "vz_axi_tile"] + TILE_SRC + ["vz_axi_tile.sv"],
                      ["-GEPI=0", "--top-module", "vz_axi_tile"] + TILE_SRC + ["vz_axi_tile.sv"]):
            p = subprocess.run(["verilator", "--lint-only", "-Wall", "-I."] + extra, cwd=RTL, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            self.assertNotIn("%Warning", p.stderr)

    def test_lane_extremes(self):
        exe = os.path.join("/tmp", f"vz_lane_{os.getpid()}.vvp")
        subprocess.run(["iverilog", "-g2012", "-o", exe, "vz_qmv_lane.sv", "tb/tb_lane.sv"], cwd=RTL, check=True)
        out = subprocess.run(["vvp", "-n", exe], capture_output=True, text=True).stdout
        os.remove(exe)
        self.assertIn("dot=-121920 (expect -121920)", out)

    def test_tile_random_bit_exact(self):
        for rows, groups, wbase, seed in [(13, 5, 7, 0), (53, 25, 0, 1), (88, 45, 14, 2), (4, 64, 1000, 3)]:
            r = hdl("random", "--rows", str(rows), "--groups", str(groups), "--wbase", str(wbase), "--seed", str(seed))
            self.assertEqual((r["pass"], r["fail"]), (r["results"], 0), r)
            self.assertEqual(r["errtests"], "10/10", r.get("errtest_failures"))
            self.assertLessEqual(r["sim_cycles"], r["cycles_ideal"] + 4)       # one group per cycle per lane

    def test_tile_rejects_oversized_command(self):
        r = hdl("random", "--rows", "89", "--groups", "45", "--seed", "2")    # 23 x 45 = 1035 > 1024 results
        self.assertEqual(r["pass"], 0)
        self.assertEqual(r["sim_cycles"], 0)

    def test_cluster_noc_bit_exact(self):
        for rows, groups, seed in [(37, 6, 3), (61, 12, 5)]:
            r = hdl("random", "--cluster", "--rows", str(rows), "--groups", str(groups), "--seed", str(seed))
            self.assertEqual((r["pass"], r["fail"]), (r["results"], 0), r)

    def test_axi_wrapper(self):
        # H1.3: everything through AXI4-Lite + AXI4-Stream; random load gaps, result backpressure, HOLD
        for args in (["--rows", "13", "--groups", "5", "--seed", "0"],
                     ["--rows", "53", "--groups", "25", "--seed", "1", "--gap", "30", "--bp", "40", "--hold"],
                     ["--rows", "6", "--groups", "64", "--wbase", "900", "--seed", "2", "--gap", "50", "--bp", "70"]):
            r = hdl("random", "--epi", "--epi-mode", "2", "--axi", *args)
            self.assertEqual((r["pass"], r["fail"]), (r["results"], 0), r)
            ok, n = map(int, r["errtests"].split("/"))
            self.assertEqual(ok, n, r.get("errtest_failures"))
            self.assertGreaterEqual(n, 23)

    def test_cluster_noc_epilogue_bit_exact(self):
        # H1.2: scale/min + sx/xs packets through the NoC, one fp32 value per row, bad metadata packet counted
        for rows, groups, seed, mode in [(37, 6, 3, "2"), (61, 12, 5, "2"), (21, 9, 7, "1")]:
            r = hdl("random", "--cluster", "--epi", "--epi-mode", mode, "--rows", str(rows), "--groups", str(groups),
                    "--seed", str(seed))
            self.assertEqual((r["pass"], r["fail"]), (r["results"], 0), r)
            self.assertEqual(r["results"], rows)
            self.assertLess(r["result_packets"], r["result_packets_without_epilogue"])

    @unittest.skipUnless(os.path.exists(OLMOE), "OLMoE model file not present")
    def test_real_weights_tile(self):
        r = hdl("tile", "--vzm", OLMOE, "--tensor", "blk.3.wq", "--rows", "32")
        self.assertEqual((r["pass"], r["fail"]), (r["results"], 0), r)
        self.assertLess(r["float_rel_l2_vs_engine"], 1e-5)


    def test_fp32_unit_bit_exact(self):
        r = hdl("fp", "--rows", "30", "--seed", "4")
        self.assertEqual((r["pass"], r["fail"]), (r["results"], 0), r.get("mismatches"))

    def test_tile_epilogue_random_bit_exact(self):
        for rows, groups, wbase, seed in [(13, 5, 7, 0), (53, 25, 0, 1), (6, 64, 900, 2)]:
            r = hdl("random", "--epi", "--rows", str(rows), "--groups", str(groups), "--wbase", str(wbase), "--seed", str(seed))
            self.assertEqual((r["pass"], r["fail"]), (r["results"], 0), r)
            self.assertEqual(r["results"], rows)                                 # one value per row
            self.assertEqual(r["errtests"], "10/10", r.get("errtest_failures"))
            self.assertLessEqual(r["sim_cycles"], r["cycles_ideal"] + 6)
            self.assertLess(r["rel_l2_vs_float64_same_terms"], 1e-5)

    def test_tile_epilogue_pipelined_stall_reset(self):
        for rows, groups, wbase, seed, stall in [(13, 5, 7, 0, 0), (53, 25, 0, 1, 30), (88, 45, 14, 2, 30),
                                                 (6, 64, 900, 3, 50), (1, 1, 0, 5, 30), (12, 1, 0, 6, 0)]:
            r = hdl("random", "--epi", "--epi-mode", "2", "--rows", str(rows), "--groups", str(groups), "--wbase",
                    str(wbase), "--seed", str(seed), "--stall", str(stall), "--rsttest")
            self.assertEqual((r["pass"], r["fail"]), (r["results"], 0), r)
            self.assertEqual(r["results"], rows)
            self.assertEqual(r["errtests"], "12/12", r.get("errtest_failures"))
            self.assertEqual(r["sim_cycles"] - r["stalled_cycles"], r["cycles_ideal"] + 12, r)
            if stall:
                self.assertGreater(r["stalled_cycles"], 0)

    @unittest.skipUnless(os.path.exists(OLMOE), "OLMoE model file not present")
    def test_real_weights_tile_epilogue(self):
        r = hdl("tile", "--epi", "--vzm", OLMOE, "--tensor", "blk.3.wo", "--rows", "32")
        self.assertEqual((r["pass"], r["fail"]), (r["results"], 0), r)
        self.assertLess(r["float_rel_l2_vs_engine"], 1e-5)

    @unittest.skipUnless(os.path.exists(OLMOE), "OLMoE model file not present")
    def test_real_weights_tile_epilogue_pipelined(self):
        r = hdl("tile", "--epi", "--epi-mode", "2", "--stall", "20", "--vzm", OLMOE, "--tensor", "blk.3.wo", "--rows", "32")
        self.assertEqual((r["pass"], r["fail"]), (r["results"], 0), r)
        self.assertLess(r["float_rel_l2_vs_engine"], 1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=1)
