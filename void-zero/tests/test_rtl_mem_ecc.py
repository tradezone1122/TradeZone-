#!/usr/bin/env python3
"""A9: SECDED on memory WORDS (rtl/vz_mem_ecc.sv: K = 32 data bits stored as 39-bit codewords), HDL-SIM (Icarus).
rtl/tb/tb_mem_ecc.sv: 10 000 random reads against a golden array; 40 single-bit soft errors injected into stored words,
then 40 double-bit errors: every clean read exact, every single-hit read exact + corrected, every double-hit read flagged
uncorrectable, counters equal to the hits read. Mutation: the decoder's correcting flip removed -> the check fails.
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


def sim(ecc_src):
    tmp = tempfile.mkdtemp(prefix="memecc_")
    try:
        subprocess.run(["iverilog", "-g2012", "-o", os.path.join(tmp, "s"), ecc_src, os.path.join(RTL, "vz_mem_ecc.sv"),
                        os.path.join(RTL, "tb", "tb_mem_ecc.sv")], check=True, capture_output=True)
        out = subprocess.run(["vvp", "-n", os.path.join(tmp, "s")], capture_output=True, text=True, timeout=600).stdout
        m = re.search(r"RESULT reads=(\d+) single_hit_reads=(\d+) double_hit_reads=(\d+) n_corrected=(\d+) "
                      r"n_uncorrectable=(\d+) bad=(\d+)", out)
        return dict(zip(("reads", "single_hit_reads", "double_hit_reads", "n_corrected", "n_uncorrectable", "bad"),
                        map(int, m.groups())))
    finally:
        shutil.rmtree(tmp, True)


@unittest.skipUnless(shutil.which("iverilog"), "iverilog missing")
class TestMemEcc(unittest.TestCase):
    def test_soft_errors(self):
        r = sim(os.path.join(RTL, "vz_ecc_secded.sv"))
        self.assertEqual(r["bad"], 0, r)
        self.assertGreater(r["single_hit_reads"], 0)
        self.assertGreater(r["double_hit_reads"], 0)
        self.assertEqual(r["n_corrected"], r["single_hit_reads"])
        self.assertEqual(r["n_uncorrectable"], r["double_hit_reads"])
        tmp = tempfile.mkdtemp(prefix="memecc_mut_")
        try:                                                  # mutation: no correction
            src = open(os.path.join(RTL, "vz_ecc_secded.sv")).read()
            assert "c[s] = ~c[s]" in src
            mp = os.path.join(tmp, "ecc_mut.sv")
            open(mp, "w").write(src.replace("c[s] = ~c[s]", "c[s] = c[s]"))
            mr = sim(mp)
        finally:
            shutil.rmtree(tmp, True)
        self.assertGreater(mr["bad"], 0, mr)
        json.dump(dict(label="HDL-SIM (Icarus) rtl/vz_mem_ecc.sv K=32 AW=8, tests/test_rtl_mem_ecc.py", result=r,
                       mutation_no_correction_bad_reads=mr["bad"]),
                  open(os.path.join(ROOT, "results", "a_items", "mem_ecc_results.json"), "w"), indent=1)


if __name__ == "__main__":
    unittest.main()
