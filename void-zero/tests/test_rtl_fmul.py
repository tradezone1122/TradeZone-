#!/usr/bin/env python3
"""A-item: rtl/vz_fmul_pipe.sv (3-stage pipelined fp32 multiplier) — HDL-SIM (Icarus), with random stalls.
(1) bit-identical to the combinational fp_mul of rtl/vz_fp32.svh on random, special and boundary operands;
(2) independent check: equal to numpy float32 multiply wherever the IEEE result is a normal finite number and no input
is subnormal (fp_mul flushes subnormal inputs / outputs to zero by design; those cases are counted, not hidden).
        python3 tests/test_rtl_fmul.py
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


def operands(n, seed=0):
    r = np.random.default_rng(seed)
    a = r.integers(0, 2 ** 32, n, dtype=np.uint64).astype(np.uint32)
    b = r.integers(0, 2 ** 32, n, dtype=np.uint64).astype(np.uint32)
    m = n // 2                                         # half with exponents near 127 (normal products dominate)
    a[:m] = (a[:m] & 0x807FFFFF) | ((r.integers(100, 155, m).astype(np.uint32)) << 23)
    b[:m] = (b[:m] & 0x807FFFFF) | ((r.integers(100, 155, m).astype(np.uint32)) << 23)
    sp = np.array([0, 0x80000000, 0x00000001, 0x007FFFFF, 0x00800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000,
                   0x7FC00000, 0x3F800000, 0xBF800000, 0x3F7FFFFF, 0x3F800001, 0x1F800000, 0x20000000, 0x5F800000,
                   0x5F7FFFFF, 0x00FFFFFF, 0x3FFFFFFF], np.uint32)
    ga, gb = np.meshgrid(sp, sp)
    return np.concatenate([a, ga.ravel()]), np.concatenate([b, gb.ravel()])


def run(a, b, stall):
    tmp = tempfile.mkdtemp(prefix="fmul_")
    with open(os.path.join(tmp, "in.hex"), "w") as f:
        f.write("\n".join(f"{int(x):08x}{int(y):08x}" for x, y in zip(a, b)) + "\n")
    exe = os.path.join(tmp, "sim.vvp")
    subprocess.run(["iverilog", "-g2012", "-I", RTL, "-o", exe, os.path.join(RTL, "vz_fmul_pipe.sv"),
                    os.path.join(RTL, "tb", "tb_fmul_pipe.sv")], check=True, capture_output=True, text=True)
    subprocess.run(["vvp", "-n", exe, f"+IN={tmp}/in.hex", f"+N={len(a)}", f"+OUT={tmp}/out.hex", f"+STALL={stall}"],
                   check=True, capture_output=True, text=True, timeout=3600)
    with open(os.path.join(tmp, "out.hex")) as f:
        v = np.array([int(x, 16) for x in f.read().split()], np.uint32).reshape(-1, 2)
    return v[:, 0], v[:, 1]


@unittest.skipUnless(shutil.which("iverilog") and shutil.which("vvp"), "BLOCKED: Icarus Verilog not installed")
class TestFmulPipe(unittest.TestCase):
    def test_pipe(self):
        a, b = operands(20000)
        for stall in (0, 40):
            y, ref = run(a, b, stall)
            self.assertEqual(len(y), len(a))
            mism = int((y != ref).sum())
            self.assertEqual(mism, 0)
            REC[f"stall{stall}"] = dict(n=len(a), mismatches_vs_fp_mul=mism)
        with np.errstate(all="ignore"):
            ie = (a.view(np.float32) * b.view(np.float32))
        ea, eb = (a >> 23) & 255, (b >> 23) & 255
        ok_in = (ea != 0) & (eb != 0) & (ea != 255) & (eb != 255)
        mag = np.abs(ie)
        normal = ok_in & np.isfinite(ie) & (mag > np.float32(2.0 ** -126) * np.float32(1 + 2 ** -22))
        cmp = int(normal.sum())
        bad = int((y[normal] != ie.view(np.uint32)[normal]).sum())
        self.assertEqual(bad, 0)
        self.assertGreater(cmp, 10000)
        ovf = ok_in & ~np.isfinite(ie)
        self.assertTrue(np.all((y[ovf] & 0x7FFFFFFF) == 0x7F800000))
        REC["vs_numpy_ieee"] = dict(compared_normal=cmp, mismatches=bad, overflow_cases_inf=int(ovf.sum()),
                                    excluded_ftz_or_special=int(len(a) - cmp - ovf.sum()), latency_cycles=3)


def tearDownModule():
    if REC:
        os.makedirs(os.path.join(ROOT, "results", "a_items"), exist_ok=True)
        with open(os.path.join(ROOT, "results", "a_items", "fmul_pipe_results.json"), "w") as f:
            json.dump(dict(label="HDL-SIM (Icarus); no timing claim (see synth estimate)", results=REC), f, indent=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
