#!/usr/bin/env python3
"""A-item: rtl/vz_fmt_dec.sv (BF16 / FP8 E4M3 / FP8 E5M2 / MXFP4 E2M1 x E8M0 -> fp32), EXHAUSTIVE over every code
(65536 BF16, 256 + 256 FP8, 16 x 256 MXFP4) in HDL-SIM (Icarus), bit-exact against independent references:
ml_dtypes (BF16 / FP8, if installed; otherwise BLOCKED for those formats, never skipped silently) and the MXFP4
decode of src/vz_qgemm.c (E2M1 table x 2^(e-127), numpy float32 ldexp). NaN compared as NaN (sign kept).
        python3 tests/test_rtl_fmt.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RTL = os.path.join(ROOT, "rtl")
REC = {}
try:
    import ml_dtypes
except ImportError:                      # recorded as BLOCKED below
    ml_dtypes = None

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)   # src/vz_qgemm.c vz_e2m1


def run(vecs):
    tmp = tempfile.mkdtemp(prefix="fmt_")
    with open(os.path.join(tmp, "in.hex"), "w") as f:
        f.write("\n".join(f"{(fm << 24) | (sc << 16) | c:07x}" for fm, sc, c in vecs) + "\n")
    exe = os.path.join(tmp, "sim.vvp")
    subprocess.run(["iverilog", "-g2012", "-o", exe, os.path.join(RTL, "vz_fmt_dec.sv"),
                    os.path.join(RTL, "tb", "tb_fmt_dec.sv")], check=True, capture_output=True, text=True)
    subprocess.run(["vvp", "-n", exe, f"+IN={tmp}/in.hex", f"+N={len(vecs)}", f"+OUT={tmp}/out.hex"], check=True,
                   capture_output=True, text=True, timeout=3600)
    with open(os.path.join(tmp, "out.hex")) as f:
        return np.array([int(x, 16) for x in f.read().split()], np.uint32)


def same(got_bits, ref_f32):
    ref = np.asarray(ref_f32, np.float32)
    g = got_bits.view(np.float32)
    rb = ref.view(np.uint32)
    nan = np.isnan(ref)
    ok = np.where(nan, np.isnan(g) & ((got_bits >> 31) == (rb >> 31)), got_bits == rb)
    return int((~ok).sum()), int(nan.sum())


@unittest.skipUnless(shutil.which("iverilog") and shutil.which("vvp"), "BLOCKED: Icarus Verilog not installed")
class TestFmtDec(unittest.TestCase):
    def test_mxfp4(self):
        vecs = [(3, s, c) for s in range(256) for c in range(16)]
        got = run(vecs)
        with np.errstate(over="ignore"):
            ref = np.array([np.nan if s == 255 else np.ldexp(E2M1[c], s - 127) for _, s, c in vecs], np.float32)
        ref = np.where(np.isnan(ref), np.copysign(np.float32(np.nan), E2M1[[c for _, _, c in vecs]]), ref).astype(np.float32)
        bad, nn = same(got, ref)
        self.assertEqual(bad, 0)
        REC["mxfp4_e2m1_e8m0"] = dict(codes=len(vecs), mismatches=bad, nan_codes=nn, reference="src/vz_qgemm.c decode",
                                      overflow_to_inf=int(np.isinf(ref).sum()))

    def test_fp8_bf16(self):
        if ml_dtypes is None:
            REC["fp8_bf16"] = "BLOCKED: ml_dtypes not installed (independent reference unavailable)"
            self.skipTest("BLOCKED: ml_dtypes not installed")
        for name, fm, n, dt in (("fp8_e4m3", 1, 256, ml_dtypes.float8_e4m3fn), ("fp8_e5m2", 2, 256, ml_dtypes.float8_e5m2),
                                ("bf16", 0, 65536, ml_dtypes.bfloat16)):
            codes = np.arange(n, dtype=np.uint16 if n > 256 else np.uint8)
            got = run([(fm, 0, int(c)) for c in codes])
            ref = codes.view(dt).astype(np.float32)
            if name == "bf16":                                       # BF16 -> fp32 is a pure bit shift: compare bits
                bad = int((got != (codes.astype(np.uint32) << 16)).sum())
                nn = int(np.isnan(ref).sum())
            else:
                bad, nn = same(got, ref)
            self.assertEqual(bad, 0, name)
            REC[name] = dict(codes=n, mismatches=bad, nan_codes=nn, reference=f"ml_dtypes {ml_dtypes.__version__}")


def tearDownModule():
    if REC:
        os.makedirs(os.path.join(ROOT, "results", "a_items"), exist_ok=True)
        with open(os.path.join(ROOT, "results", "a_items", "fmt_dec_results.json"), "w") as f:
            json.dump(dict(label="HDL-SIM (Icarus), exhaustive, bit-exact", results=REC), f, indent=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
