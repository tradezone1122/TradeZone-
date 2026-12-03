#!/usr/bin/env python3
"""A-item: NoC virtual channels — rtl/vz_mesh_router_vc.sv (2 VCs) vs rtl/vz_mesh_router.sv (H8, one FIFO per port),
one router at (1,1) of a 3x3 mesh, random traffic of two classes. HDL-SIM (Icarus), cycle counts only.
Checks (both routers): every output flit was injected exactly once, leaves on its XY port, per (input, output, class)
order is kept, and the flits not delivered fit in the FIFOs (none lost). VC property: with class 0 never accepted at
the local output (a full request buffer), class-1 flits to the local output keep flowing in the VC router, while in
the single-FIFO router they are stuck behind class-0 heads (head-of-line blocking).   python3 tests/test_rtl_noc_vc.py
"""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RTL = os.path.join(ROOT, "rtl")
REC = {}


def run(base, n=3000, acc=100, block0=0, inj=60):
    tmp = tempfile.mkdtemp(prefix="nocvc_")
    exe = os.path.join(tmp, "sim.vvp")
    src = "vz_mesh_router.sv" if base else "vz_mesh_router_vc.sv"
    subprocess.run(["iverilog", "-g2012", "-o", exe] + (["-DBASE"] if base else []) +
                   [os.path.join(RTL, src), os.path.join(RTL, "tb", "tb_router_vc.sv")], check=True, capture_output=True,
                   text=True)
    subprocess.run(["vvp", "-n", exe, f"+N={n}", f"+OUT={tmp}/log.txt", f"+ACC={acc}", f"+BLOCK0={block0}",
                    f"+INJ={inj}"], check=True, capture_output=True, text=True, timeout=3600)
    ins, outs, drop = [], [], None
    with open(os.path.join(tmp, "log.txt")) as f:
        for line in f:
            p = line.split()
            if p[0] == "IN":
                ins.append((int(p[1]), int(p[2], 16)))
            elif p[0] == "OUT":
                outs.append((int(p[1]), int(p[2], 16)))
            else:
                drop = int(p[1])
    return ins, outs, drop


def xy_port(fl):
    dx, dy = fl >> 60, (fl >> 56) & 15
    return 2 if dx > 1 else 4 if dx < 1 else 3 if dy > 1 else 1 if dy < 1 else 0


def check(tc, ins, outs, drop, cap):
    src = {fl & 0xFFFFFFFF: (p, fl) for p, fl in ins}
    tc.assertEqual(len(src), len(ins))
    seen, last = set(), defaultdict(lambda: -1)
    order_in = {fl & 0xFFFFFFFF: k for k, (_, fl) in enumerate(ins)}
    for op, fl in outs:
        fid = fl & 0xFFFFFFFF
        tc.assertIn(fid, src)
        tc.assertNotIn(fid, seen)
        seen.add(fid)
        tc.assertEqual(src[fid][1], fl)
        tc.assertEqual(op, xy_port(fl))
        key = (src[fid][0], op, (fl >> 55) & 1)
        tc.assertGreater(order_in[fid], last[key])
        last[key] = order_in[fid]
    tc.assertEqual(drop, 0)
    tc.assertLessEqual(len(ins) - len(outs), cap)


@unittest.skipUnless(shutil.which("iverilog") and shutil.which("vvp"), "BLOCKED: Icarus Verilog not installed")
class TestNocVc(unittest.TestCase):
    def test_random_traffic(self):
        for base in (False, True):
            for acc in (100, 50):
                ins, outs, drop = run(base, acc=acc)
                check(self, ins, outs, drop, cap=5 * 4 * (1 if base else 2))
                REC[f"{'single_fifo' if base else 'vc2'}_acc{acc}"] = dict(injected=len(ins), delivered=len(outs))

    def test_class_isolation(self):
        res = {}
        for base in (False, True):
            ins, outs, drop = run(base, n=4000, block0=1)
            check(self, ins, outs, drop, cap=5 * 4 * (1 if base else 2))
            loc1 = sum(1 for op, fl in outs if op == 0 and (fl >> 55) & 1)
            loc0 = sum(1 for op, fl in outs if op == 0 and not (fl >> 55) & 1)
            other = sum(1 for op, _ in outs if op != 0)
            res["single_fifo" if base else "vc2"] = dict(cycles=4000, injected=len(ins), local_class1_delivered=loc1,
                                                         local_class0_delivered=loc0, other_ports_delivered=other)
            self.assertEqual(loc0, 0)
        self.assertGreater(res["vc2"]["local_class1_delivered"], 500)
        self.assertGreater(res["vc2"]["local_class1_delivered"], 10 * max(1, res["single_fifo"]["local_class1_delivered"]))
        REC["class0_blocked_at_local_output"] = res


def tearDownModule():
    if REC:
        os.makedirs(os.path.join(ROOT, "results", "a_items"), exist_ok=True)
        with open(os.path.join(ROOT, "results", "a_items", "noc_vc_results.json"), "w") as f:
            json.dump(dict(label="HDL-SIM (Icarus), one router, random traffic; cycles only", results=REC), f, indent=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
