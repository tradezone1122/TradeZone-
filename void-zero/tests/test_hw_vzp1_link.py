"""VZP-1 off-chip memory link: rtl/vzp1_link.sv (chip side) + rtl/vzp1_link_fpga.sv (FPGA side) +
rtl/vzp1_async_fifo.sv, testbench rtl/tb/tb_vzp1_link.sv (all under hardware/void_zero_processor). HDL-SIM (Verilator).

Per run: three concurrent masters (weight reads, DMA write + read-back, CPU write + read-back) with random
back-pressure on both sides, then out-of-range / misaligned accesses (SLVERR, link stays up), response-CRC corruption
(SLVERR, counted, link stays up), FPGA mute (timeout -> ERROR, every access fails fast, CTRL.RESET recovers) and a wrong
sequence number (protocol error -> ERROR -> recovery). The testbench checks every data word itself; the pin-level byte
trace is then checked independently by tools/vzp1_link_model.py (framing, CRC, sequence, status and read data against
its own memory model). Random initial state of every flop (Verilator --x-initial unique, +verilator+rand+reset+2). Clock ratios core:link = 10:7.3, 4:23 (slow link), 15:4 (fast link); weight beat 256 and 64 bits.
Results -> hardware/void_zero_processor/results/vzp1_link.json
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vzp1_link_model as M  # noqa: E402

HW = os.path.join(ROOT, "hardware", "void_zero_processor")
SRCS = [os.path.join(HW, "rtl", s) for s in ("vzp1_async_fifo.sv", "vzp1_link.sv", "vzp1_link_fpga.sv",
                                              os.path.join("tb", "tb_vzp1_link.sv"))]
HAVE = shutil.which("verilator") is not None
TMP = tempfile.mkdtemp(prefix="vzp1lk_")
REC = {}
_EXE = {}


def build(qw):
    if qw not in _EXE:
        d = os.path.join(TMP, f"qw{qw}")
        subprocess.run(["verilator", "--binary", "--timing", "-j", "4", "-Wno-fatal", "-Wno-lint", "-Wno-style",
                        "--x-assign", "unique", "--x-initial", "unique", "--top-module", "tb_vzp1_link", f"-GQW={qw}", "-Mdir", d, "-o", "sim"] + SRCS,
                       check=True, capture_output=True)
        _EXE[qw] = os.path.join(d, "sim")
    return _EXE[qw]


def run(qw, cp, lp, seed):
    tr = os.path.join(TMP, f"t_{qw}_{seed}.txt")
    out = subprocess.run([build(qw), f"+verilator+seed+{seed}", "+verilator+rand+reset+2", f"+cp={cp}", f"+lp={lp}", f"+seed={seed}", f"+trace={tr}"],
                         capture_output=True, text=True, timeout=900).stdout
    stat = {}
    for ln in out.splitlines():
        p = ln.split()
        if p[:1] == ["STAT"]:
            stat[p[1]] = int(p[2], 16) if p[1].endswith("status") else int(p[2])
    fails = [ln for ln in out.splitlines() if ln.startswith("FAIL")]
    done = [ln for ln in out.splitlines() if ln.startswith("DONE")]
    model = M.check_trace(tr, 14)
    os.remove(tr)
    return stat, fails, done, model


@unittest.skipUnless(HAVE, "verilator not installed")
class TestVzp1Link(unittest.TestCase):
    def check(self, name, qw, cp, lp, seed):
        stat, fails, done, model = run(qw, cp, lp, seed)
        REC[name] = dict(label="HDL-SIM (Verilator) + Python reference trace check", qw=qw, core_ns=cp, link_ns=lp,
                         seed=seed, tb=stat, model={k: v for k, v in model.items() if k != "problems"},
                         problems=model["problems"], tb_fail_lines=fails[:20])
        self.assertEqual(done, ["DONE errors=0"], fails[:10])
        # reference model: no framing / CRC / sequence problem on requests, all data and statuses as modelled
        self.assertEqual(model["problems"], [])
        for k in ("data_mismatch", "status_mismatch", "type_mismatch", "bad_req_crc", "truncated_requests",
                  "extra_rx_bytes", "words_unchecked"):
            self.assertEqual(model[k], 0, k)
        # the injected faults, exactly: 2 corrupted response CRCs (P3), 1 wrong sequence (P5), the muted response (P4:
        # missing, or truncated if it had started), 4 range / alignment errors (P2); 3 link epochs (two recoveries).
        # The P5 response may be cut by the recovery reset (chip detects the bad sequence on its first byte; on a
        # slow link the FPGA has not finished sending) -> truncated; its sequence is still checked.
        self.assertEqual(model["bad_resp_crc"], 2)
        self.assertEqual(model["seq_mismatch"], 1)
        self.assertIn(model["missing_responses"] + model["truncated_responses"], (1, 2))
        self.assertGreaterEqual(model["missing_responses"] + model["truncated_responses"], 1)
        self.assertEqual(model["resp_err_range"], 4)
        self.assertEqual(model["epochs"], 3)
        self.assertGreater(model["words_read"], 600 if qw == 64 else 1000)   # traffic volume sanity floor
        self.assertEqual(stat["p4_status"] & 0xF, 0x6)            # ERROR, cause timeout
        self.assertEqual(stat["p5_status"] & 0xF, 0xA)            # ERROR, cause protocol

    def test_qw256_core10_link7(self):
        self.check("qw256_core10_link7.3", 256, 10.0, 7.3, 1)

    def test_qw256_slow_link(self):
        self.check("qw256_core4_link23", 256, 4.0, 23.0, 2)

    def test_qw256_fast_link(self):
        self.check("qw256_core15_link4", 256, 15.0, 4.0, 3)

    def test_qw64(self):
        self.check("qw64_core10_link13", 64, 10.0, 13.1, 4)

    def test_model_selfcheck(self):
        # encode / decode helpers agree with the documented examples
        self.assertEqual(M.crc8(b"123456789"), 0xF4)                 # CRC-8 (poly 0x07) check value
        rq = M.request(M.CMD_READ, 3, 0x100, 2)
        self.assertEqual(list(rq[:7]), [0x13, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00])
        self.assertEqual(M.crc8(rq), 0)                              # CRC over packet incl. CRC byte = 0
        rs = M.response(M.RSP_ERR, 3, M.ST_RANGE)
        self.assertEqual(list(rs[:2]), [0xE3, 0x02])


@unittest.skipUnless(shutil.which("yosys-smtbmc") is not None, "yosys-smtbmc not installed")
class TestVzp1LinkFormal(unittest.TestCase):
    def test_async_fifo_induction(self):
        # FORMAL: rtl/vzp1_async_fifo.sv, two arbitrary clocks; k-induction depth 12 (the BMC base case, depth 14,
        # is run by formal/fv_vzp1_async_fifo.sh 14 12 bmc: about 15 minutes, recorded in results/vzp1_link.json)
        r = subprocess.run(["bash", os.path.join(HW, "formal", "fv_vzp1_async_fifo.sh"), "14", "12", "ind"],
                           capture_output=True, text=True, timeout=3000, env=dict(os.environ, TMPDIR=TMP))
        REC["formal_async_fifo_induction"] = dict(label="FORMAL (yosys clk2fflogic + yosys-smtbmc z3)",
                                                  out=r.stdout.strip().splitlines()[-2:])
        self.assertEqual(r.returncode, 0, r.stdout[-2000:])
        self.assertIn("PROVEN", r.stdout)


def tearDownModule():
    if REC:
        out = os.path.join(HW, "results", "vzp1_link.json")
        old = {}
        if os.path.exists(out):
            with open(out) as f:
                old = json.load(f).get("runs", {})
        old.update(REC)                       # keep entries of tests not run this time (e.g. the long BMC record)
        with open(out, "w") as f:
            json.dump(dict(label="HDL-SIM (Verilator 5.020) + FORMAL; tests/test_hw_vzp1_link.py", runs=old), f,
                      indent=1)
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
