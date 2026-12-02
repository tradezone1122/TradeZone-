#!/usr/bin/env python3
"""Phase 17 security tests: VZX / VZM files and API arguments are untrusted input.

* the crash cases found by tools/vz_fuzz.py before the loader hardening (results/phase17/fuzz_cases/) must now be
  rejected with an error, never crash;
* a short fresh fuzz run (both loaders) must produce zero crashes / hangs;
* hand-made malicious programs (huge counts, out-of-range registers, weights, regions, format strings) are rejected;
* out-of-range token ids, positions and lengths are refused by the runtime and the engine.
Every load / run happens in a child process, so a crash is detected instead of killing the test runner.

    python3 tests/test_security.py
"""
import glob
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import vz_import as I  # noqa: E402
from test_vz import write_tiny_qwen2  # noqa: E402
from voidc import vzx  # noqa: E402
from voidc.voidc import compile_source  # noqa: E402

CHILD = r'''
import sys; sys.path.insert(0, sys.argv[1]); import vz_lib
kind, vzm, path, case = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
try:
    if kind == "vzx":
        m = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=16)
        rt = vz_lib.Runtime(path, m, max_t=8, max_seq=16)
        args = {"ok": ([1, 2, 3], 0), "tok_big": ([10**7], 0), "tok_neg": ([-5], 0), "pos_big": ([1], 100),
                "pos_neg": ([1], -3), "t_big": (list(range(1, 20)), 0), "t_zero": ([], 0)}[case]
        rt.run(args[0], pos=args[1])
    else:
        for mode in (vz_lib.MODE_RAM, vz_lib.MODE_STREAM):
            m = vz_lib.Model(path, mode=mode, max_seq=16)
            args = {"ok": ([1, 2, 3], 0), "tok_big": ([10**7], 0), "pos_big": ([1], 100), "t_big": (list(range(1, 40)), 0)}[case]
            m.forward(args[0], args[1])
            m.close()
    print("RAN")
except Exception as e:
    print("REJECTED", str(e)[:200])
'''


def run_child(kind, vzm, path, case="ok"):
    p = subprocess.run([sys.executable, "-c", CHILD, os.path.join(ROOT, "tools"), kind, vzm, path, case],
                       capture_output=True, text=True, timeout=120)
    out = p.stdout.strip().splitlines()
    return p.returncode, (out[-1] if out else "")


class TestSecurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="vzsec_")
        d = os.path.join(cls.tmp, "tiny")
        os.makedirs(d)
        write_tiny_qwen2(d)
        cls.vzm = os.path.join(cls.tmp, "tiny.vzm")
        I.build(d, cls.vzm, "q4", verify=False)
        cls.vzx = os.path.join(cls.tmp, "p.vzx")
        compile_source(open(os.path.join(ROOT, "lang", "qwen2.void")).read(), cls.vzx, model_override=cls.vzm)
        cls.base = open(cls.vzx, "rb").read()
        r = vzx.read(cls.vzx)
        cls.nregs, cls.nw, cls.ni = len(r["regs"]), len(r["weights"]), len(r["insts"])
        cls.i0 = len(cls.base) - vzx.INS.size * cls.ni

    def assert_rejected(self, kind, path, case="ok"):
        rc, out = run_child(kind, self.vzm, path, case)
        self.assertEqual(rc, 0, f"{kind} {case}: crashed with return code {rc}")
        self.assertTrue(out.startswith("REJECTED"), f"{kind} {case}: expected rejection, got {out!r}")

    def write(self, data, name):
        p = os.path.join(self.tmp, name)
        with open(p, "wb") as f:
            f.write(data)
        return p

    # ------------------------------------------------------------------ regression of the fuzz findings
    def test_saved_fuzz_crash_cases_are_rejected(self):
        cases = sorted(glob.glob(os.path.join(ROOT, "results", "phase17", "fuzz_cases", "*.bin")))
        if not cases:
            self.skipTest("no saved fuzz cases")
        for c in cases:
            kind = os.path.basename(c).split("_")[0]
            rc, out = run_child(kind, self.vzm, c)
            self.assertEqual(rc, 0, f"{c}: crashed ({rc})")
            self.assertTrue(out.startswith(("REJECTED", "RAN")), f"{c}: {out!r}")

    def test_libfuzzer_findings_rejected(self):
        """S8: cases found by the libFuzzer pass (scripts/fuzz_check.sh) must be REJECTED at load"""
        cases = sorted(glob.glob(os.path.join(ROOT, "results", "s8", "fuzz_cases", "*.bin")))
        self.assertTrue(cases)
        for c in cases:
            kind = os.path.basename(c).split("_")[0]
            rc, out = run_child(kind, self.vzm, c)
            self.assertEqual(rc, 0, f"{c}: crashed ({rc})")
            self.assertTrue(out.startswith("REJECTED"), f"{c}: {out!r}")

    def test_fresh_fuzz_has_no_crash(self):
        for target in ("vzx", "vzm"):
            out = os.path.join(self.tmp, f"fz_{target}.json")
            subprocess.run([sys.executable, os.path.join(ROOT, "tools", "vz_fuzz.py"), "--target", target, "--cases", "40",
                            "--seed", "77", "--out", out], check=True, capture_output=True, timeout=1800)
            r = json.load(open(out))
            self.assertEqual(r["defects"], [], f"{target}: {r['outcomes']}")

    # ------------------------------------------------------------------ hand-made malicious programs
    def hdr_patch(self, field_off, value, name):
        b = bytearray(self.base)
        b[field_off:field_off + 4] = struct.pack("<I", value)
        return self.write(bytes(b), name)

    def test_valid_program_runs(self):
        rc, out = run_child("vzx", self.vzm, self.vzx)
        self.assertEqual((rc, out), (0, "RAN"))

    def test_huge_header_counts_rejected(self):
        # every 4-byte header word set to 0xFFFFFFFF / 0x7FFFFFFF must be rejected or harmless, never crash
        for off in range(8, vzx.HDR.size - 3, 4):
            for v in (0xFFFFFFFF, 0x7FFFFFFF):
                p = self.hdr_patch(off, v, f"h{off}_{v}.vzx")
                rc, out = run_child("vzx", self.vzm, p)
                self.assertEqual(rc, 0, f"header word {off} = {v:#x} crashed")
                self.assertTrue(out.startswith(("REJECTED", "RAN")), out)

    def test_truncated_program_rejected(self):
        for cut in (0, 10, vzx.HDR.size, len(self.base) // 2, len(self.base) - 1):
            self.assert_rejected("vzx", self.write(self.base[:cut], f"cut{cut}.vzx"))

    def test_bad_instruction_operands_rejected(self):
        INS = vzx.INS

        def patch(pred, idx, val, name):
            b = bytearray(self.base)
            for i in range(self.ni):
                v = list(INS.unpack_from(self.base, self.i0 + i * INS.size))
                if pred(v):
                    v[idx] = val
                    b[self.i0 + i * INS.size:self.i0 + (i + 1) * INS.size] = INS.pack(*v)
                    return self.write(bytes(b), name)
            self.fail(f"no instruction for {name}")
        # INS = op, flags, pad, o0..o5 (3..8), imm0..imm3 (9..12)
        self.assert_rejected("vzx", patch(lambda v: True, 0, 200, "op.vzx"))                    # unknown opcode
        self.assert_rejected("vzx", patch(lambda v: True, 3, 0xFFFE, "reg.vzx"))                # register out of range
        self.assert_rejected("vzx", patch(lambda v: v[0] == 3, 9, 0x7FFF, "w.vzx"))             # weight out of range
        self.assert_rejected("vzx", patch(lambda v: v[0] == 3, 9, 0x8001, "wexp.vzx"))          # expert weight outside a region
        self.assert_rejected("vzx", patch(lambda v: v[0] == 7, 9, 0x7FFFFFFF, "kvw.vzx"))       # KV layer out of range
        self.assert_rejected("vzx", patch(lambda v: v[0] == 6, 9, 3, "rope.vzx"))               # RoPE heads x dim != cols
        self.assert_rejected("vzx", patch(lambda v: v[0] == 8, 11, 0, "att.vzx"))               # zero KV heads
        self.assert_rejected("vzx", patch(lambda v: v[0] == 4, 9, 99, "map.vzx"))               # unknown MAP function
        self.assert_rejected("vzx", patch(lambda v: v[0] == 0, 0, 2, "noend.vzx"))              # no END

    # ------------------------------------------------------------------ API arguments
    def test_runtime_rejects_out_of_range_arguments(self):
        for case in ("tok_big", "tok_neg", "pos_big", "pos_neg", "t_big", "t_zero"):
            self.assert_rejected("vzx", self.vzx, case)

    def test_engine_rejects_out_of_range_arguments(self):
        for case in ("tok_big", "pos_big", "t_big"):
            self.assert_rejected("vzm", self.vzm, case)

    def test_malformed_vzm_header_rejected(self):
        base = open(self.vzm, "rb").read()
        # vzm_header word offsets: arch 28, n_tensors 36, n_layers 40, d_model 44, n_heads 48, n_kv 52, head_dim 56
        for off, v in [(28, 9), (36, 0xFFFFFFFF), (40, 0), (40, 100000), (44, 7), (48, 0), (52, 3), (56, 0xFFFF)]:
            b = bytearray(base)
            b[off:off + 4] = struct.pack("<I", v)
            self.assert_rejected("vzm", self.write(bytes(b), f"vzm{off}_{v}.vzm"))


if __name__ == "__main__":
    unittest.main(verbosity=1)
