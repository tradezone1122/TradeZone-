#!/usr/bin/env python3
"""A6: rtl/vz_mesh_vc.sv — X x Y mesh of virtual-channel routers (2 VCs), HDL-SIM (Icarus), cycle counts only.
Checks, on 2x2, 3x3 and 4x4 meshes with random traffic of both classes and random ejection back-pressure:
  every ejected flit was injected exactly once and leaves at its destination node; per (source, destination, VC)
  order is kept; mis-addressed flits are dropped and counted, nothing else is lost.
Class isolation in the whole mesh: VC 1 is never accepted at one node (a stalled response class); all VC 0 traffic is
still delivered, including flows that share links with the stalled class. (The single-FIFO H8 mesh cannot isolate
classes; the router-level comparison is tests/test_rtl_noc_vc.py.)  Formal: rtl/formal/fv_mesh_vc.ys.
"""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RTL = os.path.join(ROOT, "rtl")
REC = {}
V = 2


def run(X, Y, nper, seed, inj=50, ej=70, bn=-1, bv=1, n_bad=0, maxc=60000):
    rng = np.random.default_rng(seed)
    N = X * Y
    tmp = tempfile.mkdtemp(prefix="meshvc_")
    flits, info = [], {}
    for n in range(N):
        for v in range(V):
            for i in range(nper):
                d = int(rng.integers(0, N))
                dx, dy = d % X, d // X
                if n_bad and v == 0 and i < n_bad and n == 0:
                    dx = X                                          # outside the mesh -> dropped at the source
                f = (dx << 60) | (dy << 56) | (v << 55) | (n << 32) | ((v * nper + i) & 0xFFFF)
                flits.append(f)
                info[f] = (n, dx + dy * X if dx < X else None, v, i)
    with open(os.path.join(tmp, "t.hex"), "w") as fh:
        fh.write("\n".join(f"{f:016x}" for f in flits) + "\n")
    expect = sum(1 for f in flits if not (bn >= 0 and info[f][2] == bv and info[f][1] == bn))
    exe = os.path.join(tmp, "sim.vvp")
    subprocess.run(["iverilog", "-g2012", f"-Ptb_mesh_vc.X={X}", f"-Ptb_mesh_vc.Y={Y}", "-o", exe,
                    os.path.join(RTL, "vz_mesh_router_vc.sv"), os.path.join(RTL, "vz_mesh_vc.sv"),
                    os.path.join(RTL, "tb", "tb_mesh_vc.sv")], check=True, capture_output=True, text=True)
    r = subprocess.run(["vvp", "-n", exe, f"+TRAF={tmp}/t.hex", f"+NPER={nper}", f"+SEED={seed}", f"+INJ={inj}",
                        f"+EJ={ej}", f"+BN={bn}", f"+BV={bv}", f"+EXPECT={expect}", f"+MAXC={maxc}"],
                       check=True, capture_output=True, text=True, timeout=3600)
    shutil.rmtree(tmp, True)
    ej, res = [], None
    for ln in r.stdout.splitlines():
        p = ln.split()
        if p and p[0] == "EJ":
            ej.append((int(p[1]), int(p[2], 16), int(p[3])))
        elif p and p[0] == "RESULT":
            res = dict(kv.split("=") for kv in p[1:])
    return flits, info, ej, {k: int(v) for k, v in res.items()}


class TestMeshVC(unittest.TestCase):
    def check(self, flits, info, ej):
        seen = set()
        last = defaultdict(lambda: -1)
        for node, f, _ in ej:
            self.assertIn(f, info, "ejected flit never injected")
            self.assertNotIn(f, seen, "flit ejected twice")
            seen.add(f)
            src, dst, v, i = info[f]
            self.assertEqual(node, dst, "wrong destination")
            self.assertGreater(i, last[(src, dst, v)], "order broken within a (src, dst, vc) flow")
            last[(src, dst, v)] = i
        return seen

    def test_random_traffic(self):
        for X, Y, nper in ((2, 2, 60), (3, 3, 40), (4, 4, 30)):
            for bad in (0, 3):
                flits, info, ej, res = run(X, Y, nper, seed=X * 7 + bad, n_bad=bad)
                seen = self.check(flits, info, ej)
                n_bad = sum(1 for f in flits if info[f][1] is None)
                self.assertEqual(res["dropped"], n_bad)
                self.assertEqual(len(seen), len(flits) - n_bad, f"{X}x{Y}: flits lost")
                REC[f"{X}x{Y}_n{nper}_bad{bad}"] = dict(flits=len(flits), delivered=len(seen), dropped=res["dropped"],
                                                        cycles=res["cycles"])

    def test_class_isolation(self):
        X = Y = 4
        bn = 5                                                  # node (1, 1): VC 1 never accepted
        flits, info, ej, res = run(X, Y, 30, seed=11, bn=bn, bv=1, maxc=40000)
        seen = self.check(flits, info, ej)
        vc0 = [f for f in flits if info[f][2] == 0]
        stuck = [f for f in flits if info[f][2] == 1 and info[f][1] == bn]
        self.assertTrue(all(f in seen for f in vc0), "VC 0 traffic blocked by the stalled VC 1")
        self.assertFalse(any(f in seen for f in stuck))
        # VC 0 flows that cross node bn's links (destination bn, or XY path through it) are among those delivered
        through = [f for f in vc0 if info[f][1] == bn]
        REC["isolation_4x4"] = dict(vc0_flits=len(vc0), vc0_delivered=sum(f in seen for f in vc0),
                                    vc0_to_stalled_node=len(through), vc1_to_stalled_node=len(stuck),
                                    vc1_delivered=sum(1 for f in seen if info[f][2] == 1), cycles=res["cycles"])


def tearDownModule():
    if REC:
        os.makedirs(os.path.join(ROOT, "results", "a_items"), exist_ok=True)
        with open(os.path.join(ROOT, "results", "a_items", "mesh_vc_results.json"), "w") as f:
            json.dump(dict(label="HDL-SIM (Icarus) rtl/vz_mesh_vc.sv, 2 VCs; cycles only", results=REC), f, indent=1)


if __name__ == "__main__":
    unittest.main()
