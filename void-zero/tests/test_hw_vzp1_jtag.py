"""VZP-1 JTAG TAP + debug module (hardware/void_zero_processor/rtl/vzp1_jtag.sv), self-checking testbench
rtl/tb/tb_vzp1_jtag.sv. HDL-SIM (Verilator), random initial state of every flop. TCK : core clock = 100 : 10 ns (slow
JTAG), 10 : 37 (TCK faster than the core) and 33 : 33. Checks: IDCODE after TRST and after a TMS reset, IR capture
value, BYPASS and unknown-instruction bypass, DBG register access (ID, CTRL halt / cpu_reset / system-reset pulse,
system-bus write / read with auto-increment against a memory with random wait states, bus error -> sticky error ->
clear, unknown register, an op issued while busy), MBIST control / status, reset cause, 200 random TMS walks each
ending with five TMS = 1 in Test-Logic-Reset with IR = IDCODE, TRST in the middle of a shift.
Formal proof of the TAP properties: hardware/void_zero_processor/formal/fv_vzp1_jtag.sh (tests below run it too).
Results -> hardware/void_zero_processor/results/vzp1_jtag.json
"""
import json
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HW = os.path.join(ROOT, "hardware", "void_zero_processor")
SRCS = [os.path.join(HW, "rtl", "vzp1_jtag.sv"), os.path.join(HW, "rtl", "tb", "tb_vzp1_jtag.sv")]
HAVE = shutil.which("verilator") is not None
HAVE_FV = shutil.which("yosys") is not None and shutil.which("yosys-smtbmc") is not None
TMP = tempfile.mkdtemp(prefix="vzp1jt_")
REC = {}
_EXE = []


def build():
    if not _EXE:
        d = os.path.join(TMP, "o")
        subprocess.run(["verilator", "--binary", "--timing", "-j", "4", "-Wno-fatal", "-Wno-lint", "-Wno-style",
                        "--x-assign", "unique", "--x-initial", "unique", "--top-module", "tb_vzp1_jtag", "-Mdir", d,
                        "-o", "sim"] + SRCS, check=True, capture_output=True)
        _EXE.append(os.path.join(d, "sim"))
    return _EXE[0]


class TestVzp1Jtag(unittest.TestCase):
    def sim(self, name, tck, clk, seed):
        out = subprocess.run([build(), f"+verilator+seed+{seed}", "+verilator+rand+reset+2", f"+tck={tck}",
                              f"+clk={clk}"], capture_output=True, text=True, timeout=900).stdout
        fails = [ln for ln in out.splitlines() if ln.startswith("FAIL")]
        done = [ln for ln in out.splitlines() if ln.startswith("DONE")]
        REC[name] = dict(label="HDL-SIM (Verilator)", tck_ns=tck, clk_ns=clk, seed=seed, done=done, fails=fails[:20])
        self.assertEqual(done, ["DONE errors=0"], fails[:10])

    @unittest.skipUnless(HAVE, "verilator not installed")
    def test_slow_tck(self):
        self.sim("tck100_clk10", 100.0, 10.0, 1)

    @unittest.skipUnless(HAVE, "verilator not installed")
    def test_fast_tck(self):
        self.sim("tck10_clk37", 10.0, 37.0, 2)

    @unittest.skipUnless(HAVE, "verilator not installed")
    def test_equal(self):
        self.sim("tck33_clk33", 33.0, 33.0, 3)

    @unittest.skipUnless(HAVE_FV, "yosys / yosys-smtbmc not installed")
    def test_formal_tap(self):
        r = subprocess.run(["bash", os.path.join(HW, "formal", "fv_vzp1_jtag.sh")], capture_output=True, text=True,
                           timeout=3000, env=dict(os.environ, TMPDIR=TMP))
        REC["formal_tap"] = dict(label="FORMAL (yosys-smtbmc, z3)", out=r.stdout.strip().splitlines()[-4:])
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        self.assertIn("PROVEN", r.stdout)


def tearDownModule():
    if REC:
        with open(os.path.join(HW, "results", "vzp1_jtag.json"), "w") as f:
            json.dump(dict(label="tests/test_hw_vzp1_jtag.py", runs=REC), f, indent=1)
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
