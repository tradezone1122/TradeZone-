#!/usr/bin/env python3
"""C4: memory BIST (rtl/vz_mbist.sv, March C-) inside the SRAM macro wrapper (rtl/vz_sram_wrap.sv), HDL-SIM (Icarus).
rtl/tb/tb_mbist.sv: fault-free memory passes (10 n + 3 cycles) and the functional port reads back; 60 random faults of
each kind (stuck-at, transition both directions, idempotent coupling on rising / falling aggressor, address decoder) must all be detected, with fail_addr one of the
fault's addresses. Mutations: all elements ascending (no ⇓ elements) and the final ⇕(r0) element dropped must each
lose detections. The real SRAM macro (compiler output) behind the wrapper needs a PDK - not done.
"""
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RTL = os.path.join(ROOT, "rtl")


def sim(mbist_src):
    tmp = tempfile.mkdtemp(prefix="mbist_")
    try:
        subprocess.run(["iverilog", "-g2012", "-o", os.path.join(tmp, "s"), mbist_src,
                        os.path.join(RTL, "vz_sram_wrap.sv"), os.path.join(RTL, "tb", "tb_mbist.sv")],
                       check=True, capture_output=True)
        out = subprocess.run(["vvp", "-n", os.path.join(tmp, "s")], capture_output=True, text=True, timeout=900).stdout
        m = re.search(r"RESULT (.*)", out)
        return {k: int(v) for k, v in (kv.split("=") for kv in m.group(1).split())}
    finally:
        shutil.rmtree(tmp, True)


def mutant(old, new):
    src = open(os.path.join(RTL, "vz_mbist.sv")).read()
    assert old in src, old
    tmp = tempfile.mkdtemp(prefix="mbist_mut_")
    p = os.path.join(tmp, "m.sv")
    open(p, "w").write(src.replace(old, new, 1))
    try:
        return sim(p)
    finally:
        shutil.rmtree(tmp, True)


@unittest.skipUnless(shutil.which("iverilog"), "iverilog missing")
class TestMbist(unittest.TestCase):
    def test_march_c_minus(self):
        r = sim(os.path.join(RTL, "vz_mbist.sv"))
        self.assertEqual(r["clean_fail"], 0, r)
        self.assertEqual(r["func_bad"], 0, r)
        self.assertLessEqual(r["cycles"], 10 * r["n"] + 8, r)
        for k in ("saf", "tf", "cfr", "af", "cff"):
            self.assertEqual(r[k], r["trials"], (k, r))
        self.assertEqual(r["bad_addr"], 0, r)
        m_up = mutant("assign mem_addr = (e == 3'd3 || e == 3'd4) ? ~a : a;", "assign mem_addr = a;")
        m_nofinal = mutant("if (e == 3'd5) begin run <= 1'b0;", "if (e == 3'd4) begin run <= 1'b0;")
        lost = lambda m: sum(r[k] - m[k] for k in ("saf", "tf", "cfr", "af", "cff"))
        self.assertGreater(lost(m_up), 0, m_up)
        self.assertGreater(lost(m_nofinal), 0, m_nofinal)
        json.dump(dict(label="HDL-SIM (Icarus) rtl/vz_mbist.sv + rtl/vz_sram_wrap.sv AW=6 DW=16, tests/test_rtl_mbist.py",
                       result=r, mutation_all_ascending=m_up, mutation_no_final_read=m_nofinal,
                       note="word-wide backgrounds only: intra-word coupling not targeted; behavioural array model, "
                            "the compiled SRAM macro needs a PDK"),
                  open(os.path.join(ROOT, "results", "a_items", "mbist_results.json"), "w"), indent=1)


if __name__ == "__main__":
    unittest.main()
