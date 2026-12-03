#!/usr/bin/env python3
"""A7 (partial): rtl/vz_mx_lane.sv, the MXFP4 integer lane for the QMV path, in HDL-SIM (Icarus).
Checked bit-exact against an independent numpy reference built from the E2M1 table of src/vz_qgemm.c:
  dot_lo = sum_{k<32} 2*e2m1(code_k) * act_k,  dot_hi = same for k >= 32 (MX block 32 -> two blocks per Q4 group).
Vectors: every code 0..15 at every element position with act = +127 / -128 / mixed; extreme magnitudes (all codes
+-6, act +-127/-128); 2 000 random vectors. Also checks the block value reconstructs the fp32 MXFP4 decode
(dot * 2^(e-128) == sum e2m1 * 2^(e-127) * act) for random E8M0 scales.
The epilogue with E8M0 scales is NOT wired into the QMV unit yet (docs/VOID_ZERO_REMAINING_WORK.md).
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
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)   # src/vz_qgemm.c


def pack(codes):                     # 64 codes -> 32 bytes, byte j = code j | code j+32 << 4
    b = (codes[:32] & 15) | ((codes[32:] & 15) << 4)
    return int.from_bytes(bytes(b.astype(np.uint8).tolist()), "little")


def ref(codes, act):
    v = (2 * E2M1[codes]).astype(np.int64)
    a = act.astype(np.int64)
    return int((v[:32] * a[:32]).sum()), int((v[32:] * a[32:]).sum())


@unittest.skipUnless(shutil.which("iverilog"), "BLOCKED: iverilog not installed")
class TestMxLane(unittest.TestCase):
    def sim(self, C, X):
        tmp = tempfile.mkdtemp(prefix="mxl_")
        self.addCleanup(shutil.rmtree, tmp, True)
        with open(os.path.join(tmp, "c.hex"), "w") as f:
            f.write("\n".join(f"{pack(c):064x}" for c in C) + "\n")
        with open(os.path.join(tmp, "x.hex"), "w") as f:
            f.write("\n".join(f"{int.from_bytes(bytes((x & 255).astype(np.uint8).tolist()), 'little'):0128x}"
                              for x in X) + "\n")
        exe = os.path.join(tmp, "sim.vvp")
        subprocess.run(["iverilog", "-g2012", "-o", exe, os.path.join(RTL, "vz_mx_lane.sv"),
                        os.path.join(RTL, "tb", "tb_mx_lane.sv")], check=True, capture_output=True, text=True)
        subprocess.run(["vvp", "-n", exe, f"+C={tmp}/c.hex", f"+X={tmp}/x.hex", f"+OUT={tmp}/o.txt",
                        f"+N={len(C)}"], check=True, capture_output=True, text=True, timeout=1800)
        return [tuple(map(int, ln.split())) for ln in open(os.path.join(tmp, "o.txt")).read().split("\n") if ln]

    def test_lane(self):
        rng = np.random.default_rng(7)
        C, X = [], []
        for pos in range(64):                                  # every code at every position, others zero
            for c in range(16):
                for av in (127, -128):
                    cc = np.zeros(64, np.int64); cc[pos] = c
                    xx = np.zeros(64, np.int64); xx[pos] = av
                    C.append(cc); X.append(xx)
        for s in (7, 15):                                      # extremes: all +6 / all -6
            for av in (127, -128):
                C.append(np.full(64, s, np.int64)); X.append(np.full(64, av, np.int64))
        for _ in range(2000):
            C.append(rng.integers(0, 16, 64)); X.append(rng.integers(-128, 128, 64))
        got = self.sim(C, X)
        exp = [ref(c, x) for c, x in zip(C, X)]
        self.assertEqual(len(got), len(exp))
        bad = [i for i, (g, e) in enumerate(zip(got, exp)) if g != e]
        self.assertEqual(bad, [], f"first mismatch {bad[:1]}")
        # the integer block value reconstructs the fp32 MXFP4 decode for any E8M0 scale (exact in float64)
        for i in range(200):
            c, x = C[-1 - i], X[-1 - i]
            e0, e1 = rng.integers(100, 150, 2)
            fl = (E2M1[c[:32]].astype(np.float64) * 2.0 ** (e0 - 127) * x[:32]).sum() + \
                 (E2M1[c[32:]].astype(np.float64) * 2.0 ** (e1 - 127) * x[32:]).sum()
            lo, hi = got[-1 - i]
            self.assertEqual(lo * 2.0 ** (e0 - 128) + hi * 2.0 ** (e1 - 128), fl)
        os.makedirs(os.path.join(ROOT, "results", "a_items"), exist_ok=True)
        with open(os.path.join(ROOT, "results", "a_items", "mx_lane_results.json"), "w") as f:
            json.dump(dict(label="HDL-SIM (Icarus) rtl/vz_mx_lane.sv vs numpy reference (E2M1 table of src/vz_qgemm.c)",
                           vectors=len(C), mismatches=len(bad), epilogue_wired=False), f, indent=1)


if __name__ == "__main__":
    unittest.main()
