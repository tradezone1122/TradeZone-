#!/usr/bin/env python3
"""A9 reliability: SECDED ECC (rtl/vz_ecc_secded.sv) on every link of the VC mesh (rtl/vz_mesh_vc.sv, ECC = 1).

FORMAL (Yosys SAT, all data words, all one / two bit error positions): codec at K = 8 and 32 here (64 and 256 in
results/a_items/formal/formal_ecc_k*.txt), plus a mutation (decoder that does not flip the bad bit) that MUST fail.
HDL-SIM (Icarus) on a 3 x 3 mesh, random traffic of both classes, random back-pressure:
  ECC = 1, no faults           -> every flit delivered once, at its destination, in order (same checks as A6);
  ECC = 1, one wire flipped on a random link EVERY cycle -> same, corrected > 0, uncorrectable == 0;
  ECC = 1, two wires flipped   -> uncorrectable > 0 and corrected == 0 (detected, never silently mis-corrected).
Labels: FORMAL / HDL-SIM; no frequency or area claim here (synthesis estimate in results/a_items/ecc_synth.txt).
"""
import json
import os
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RTL = os.path.join(ROOT, "rtl")
REC = {}
X = Y = 3
NPER = 30


def traffic(seed):
    rng = np.random.default_rng(seed)
    N = X * Y
    fl, info = [], {}
    for n in range(N):
        for v in range(2):
            for i in range(NPER):
                d = int(rng.integers(0, N))
                f = ((d % X) << 60) | ((d // X) << 56) | (v << 55) | (n << 32) | (v * NPER + i)
                fl.append(f)
                info[f] = (n, d, v, i)
    return fl, info


def sim(tmp, fault, fper, maxc, seed=3):
    fl, info = traffic(seed)
    with open(os.path.join(tmp, "t.hex"), "w") as fh:
        fh.write("\n".join(f"{f:016x}" for f in fl) + "\n")
    r = subprocess.run(["vvp", "-n", os.path.join(tmp, "s"), f"+TRAF={tmp}/t.hex", f"+NPER={NPER}", f"+SEED={seed}",
                        "+INJ=50", "+EJ=70", "+BN=-1", "+BV=1", f"+EXPECT={len(fl)}", f"+MAXC={maxc}",
                        f"+FAULT={fault}", f"+FPER={fper}"], check=True, capture_output=True, text=True, timeout=1800)
    ej, res = [], None
    for ln in r.stdout.splitlines():
        p = ln.split()
        if p and p[0] == "EJ":
            ej.append((int(p[1]), int(p[2], 16)))
        elif p and p[0] == "RESULT":
            res = {k: int(v) for k, v in (kv.split("=") for kv in p[1:])}
    return fl, info, ej, res


class TestEccFormal(unittest.TestCase):
    def prove(self, src, K):
        ys = (f"read_verilog -sv -formal -I{RTL} -DFORMAL {src} {RTL}/formal/fv_ecc.sv\nchparam -set K {K} fv_ecc\n"
              "hierarchy -top fv_ecc\nproc\nflatten\nopt -fast\nsat -prove-asserts -set-assumes -verify -timeout 900\n")
        with tempfile.NamedTemporaryFile("w", suffix=".ys", delete=False) as f:
            f.write(ys)
        try:
            return subprocess.run(["yosys", "-q", "-s", f.name], capture_output=True, text=True, timeout=1200).returncode
        finally:
            os.unlink(f.name)

    @unittest.skipUnless(shutil.which("yosys"), "yosys missing")
    def test_secded_proven(self):
        for K in (8, 32):
            self.assertEqual(self.prove(os.path.join(RTL, "vz_ecc_secded.sv"), K), 0, f"SECDED K={K} not proven")
        REC["formal"] = "PROVEN K=8,32 (this run)"

    @unittest.skipUnless(shutil.which("yosys"), "yosys missing")
    def test_mutation_caught(self):
        src = open(os.path.join(RTL, "vz_ecc_secded.sv")).read()
        mut = src.replace("c[s] = ~c[s];", "c[s] = c[s];")
        self.assertNotEqual(src, mut)
        with tempfile.NamedTemporaryFile("w", suffix=".sv", delete=False) as f:
            f.write(mut)
        try:
            self.assertNotEqual(self.prove(f.name, 8), 0, "proof did not catch a decoder that never corrects")
        finally:
            os.unlink(f.name)
        REC["mutation"] = "caught"


@unittest.skipUnless(shutil.which("iverilog"), "iverilog missing")
class TestEccMesh(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="ecc_")
        subprocess.run(["iverilog", "-g2012", f"-Ptb_mesh_vc.X={X}", f"-Ptb_mesh_vc.Y={Y}", "-Ptb_mesh_vc.ECC=1", "-o",
                        os.path.join(cls.tmp, "s"), os.path.join(RTL, "vz_ecc_secded.sv"),
                        os.path.join(RTL, "vz_mesh_router_vc.sv"), os.path.join(RTL, "vz_mesh_vc.sv"),
                        os.path.join(RTL, "tb", "tb_mesh_vc.sv")], check=True, capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)

    def delivered_exactly(self, fl, info, ej):
        seen, last = set(), {}
        for node, f in ej:
            self.assertIn(f, info, "corrupted or unknown flit ejected")
            self.assertNotIn(f, seen, "flit ejected twice")
            seen.add(f)
            src, dst, v, i = info[f]
            self.assertEqual(node, dst, "wrong destination")
            self.assertGreater(i, last.get((src, dst, v), -1), "order broken")
            last[(src, dst, v)] = i
        self.assertEqual(len(seen), len(fl), "flits lost")

    def test_no_fault(self):
        fl, info, ej, res = sim(self.tmp, 0, 0, 60000)
        self.delivered_exactly(fl, info, ej)
        self.assertEqual((res["corrected"], res["uncorrectable"]), (0, 0))
        REC["no_fault"] = res

    def test_single_wire_faults_corrected(self):
        fl, info, ej, res = sim(self.tmp, 1, 1, 60000)
        self.delivered_exactly(fl, info, ej)
        self.assertGreater(res["corrected"], 0)
        self.assertEqual(res["uncorrectable"], 0)
        REC["single_fault_every_cycle"] = res

    def test_double_wire_faults_detected(self):
        fl, info, ej, res = sim(self.tmp, 2, 1, 3000)
        self.assertGreater(res["uncorrectable"], 0)
        self.assertEqual(res["corrected"], 0, "a double error was mis-corrected as a single one")
        REC["double_fault_every_cycle"] = dict(res, note="uncorrectable flits are delivered as received and counted; "
                                                    "corrupted headers may misroute, so delivery is not checked")


def tearDownModule():
    if REC:
        os.makedirs(os.path.join(ROOT, "results", "a_items"), exist_ok=True)
        with open(os.path.join(ROOT, "results", "a_items", "ecc_results.json"), "w") as f:
            json.dump(dict(label="FORMAL (Yosys SAT) + HDL-SIM (Icarus) rtl/vz_ecc_secded.sv on rtl/vz_mesh_vc.sv ECC=1, "
                                 "3x3 mesh, 2 VCs; cycles only", results=REC), f, indent=1)


if __name__ == "__main__":
    unittest.main()
