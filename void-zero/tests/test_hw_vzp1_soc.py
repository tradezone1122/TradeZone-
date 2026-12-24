#!/usr/bin/env python3
"""VZP-1 chip, end to end (HDL-SIM, Verilator; hardware/void_zero_processor/rtl/vzp1_top.sv + the FPGA companion
endpoint rtl/vzp1_link_fpga.sv and a behavioural FPGA memory, tb_vzp1_top.sv):
power-up -> boot ROM (RAM clear, reset cause, firmware image loaded from the FPGA memory over the link, checksum) ->
firmware (fw/vzp1/app.c) -> engine out of reset, VZX-H program + descriptors written through the engine registers ->
START -> the engine's DMA port reads x from the FPGA memory, the QMV unit streams Q4 weights from the FPGA memory over
the link, VPU SILU, DMA write of the result back to the FPGA memory -> completion interrupt -> firmware copies the
engine memory to the FPGA memory -> DBG_END.
Checked against the bit-exact device model tools/vz_a5.py seq2_exec (VZP-1 limits): engine memory results and the
DMA-written words, bit for bit; engine error codes; interrupt count; UART pin output == debug console; boot ROM error
paths; watchdog, software and debugger resets (reset cause); JTAG debugger (IDCODE, halt, system-bus access); MBIST of
every macro through JTAG with and without injected stuck-at faults; SECDED correction of a faulty RAM bit while the
firmware runs from it; three core / link clock ratios.
No timing claims: cycle counts are simulation cycles of this RTL with this behavioural FPGA memory."""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import vz_a5 as A  # noqa: E402
import vz_vpu as V  # noqa: E402
import vzp1_sim as S  # noqa: E402
from test_rtl_a5 import rand_q4  # noqa: E402

HAVE = all(shutil.which(t) for t in ("verilator", "clang", "ld.lld", "llvm-objcopy"))
OUT = os.path.join(ROOT, "hardware", "void_zero_processor", "results", "vzp1_soc_e2e.json")
QLIM = dict(LANES=2, BANK_AW=6)
REC = {}


def ham_pos(k):
    """codeword position of data bit k (rtl/vz_ecc_secded.sv: check bits at powers of two, bit 0 overall parity)"""
    p, n = 3, -1
    while True:
        if p & (p - 1):
            n += 1
            if n == k:
                return p
        p += 1


@unittest.skipUnless(HAVE, "verilator / clang rv32 not installed")
class TestVzp1Soc(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="vzp1soc_")
        cls.rom_hex, cls.rom, cls.app = S.build_firmware(cls.tmp)
        cls.exe = S.compile_tb(cls.tmp)
        rng = np.random.default_rng(11)
        cls.M, cls.K = 32, 128
        codes, meta = rand_q4(rng, cls.M, cls.K)
        x = rng.standard_normal(cls.K).astype(np.float32).view(np.uint32)
        img = A.ExtImage()
        co, mo, cls.xo = img.add(codes), img.add(meta), img.add(x.tobytes())
        cls.ro = img.add(b"\0" * 512)
        p = os.path.join(cls.tmp, "ext.bin")
        img.write(p)
        cls.extb = A.read_bytes(p)
        mem = np.zeros(256, np.uint32)
        mem[2:13] = A.qmv_desc(co, mo, cls.M, cls.K, 128, 16, blk=16)
        mem[96:104] = [0, cls.xo, 128, cls.K, 0, 0, 0, 0]           # DMAD read x -> 128
        mem[104:112] = [1, cls.ro, 64, cls.M, 0, 0, 0, 0]           # DMAD write SILU result -> FPGA memory
        cls.mem = mem
        cls.prog = [A.h2_ins("DMAD", a=96), A.h2_ins("QMVD", a=2),
                    A.h2_ins("VPU", sub=V.VOP["SILU"], ln=cls.M, a=16, d=64), A.h2_ins("DMAD", a=104), A.h2_ins("END")]
        cls.ref = mem.copy()
        cls.model = A.seq2_exec(cls.ref, cls.prog, cls.extb, L=2, DMAX=16, QLIM=QLIM, XU=0)
        assert cls.model["err"] == "done"
        cls.dmaw = np.array([cls.model["dma_writes"][cls.ro + 4 * i] for i in range(cls.M)], np.uint32)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)
        old = json.load(open(OUT)) if os.path.exists(OUT) else {}
        old.update(REC)
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w") as f:
            json.dump(old, f, indent=1, sort_keys=True)

    def go(self, prog=None, extra=(), **kw):
        prog = prog or self.prog
        fm = S.fpga_image(self.app, prog, self.mem[:112], 0, 16, 80, self.extb, **kw)
        a = S.RES_OFF // 4
        n = (S.EXT_OFF + len(self.extb)) // 4 - a
        r = S.run(self.exe, self.rom_hex, fm, a, n, extra=list(extra))
        d = r["dump"]
        e = (S.EXT_OFF + self.ro) // 4 - a
        r["res"], r["status"], r["dma"] = d[:80], [int(v) for v in d[80:88]], d[e:e + self.M]
        self.assertEqual(r["tb_errors"], 0, r["fails"] + r["stdout"].splitlines()[-30:])
        self.assertEqual(r["traps"], [])
        return r

    def check_job(self, r, name):
        self.assertTrue(np.array_equal(r["res"], self.ref[16:96]), f"{name}: engine memory != model")
        self.assertTrue(np.array_equal(r["dma"], self.dmaw), f"{name}: DMA-written words != model")
        st = r["status"]
        self.assertEqual((st[0] >> 2) & 15, 0)                  # engine err_code
        self.assertEqual(st[0] & 2, 2)                          # done
        self.assertEqual(st[2], self.model["exec"])             # instructions executed
        self.assertEqual(st[4], 1)                              # one engine interrupt taken
        self.assertEqual(r["link"]["n_err"], 0)

    def test_e2e_clock_ratios(self):
        """the whole flow at core / link periods 10 / 13.7, 10 / 37 (slow link), 10 / 4 (fast link) ns"""
        for cp, lp in ((10, 13.7), (10, 37), (10, 4)):
            r = self.go(extra=[f"+cp={cp}", f"+lp={lp}", "+seed=3"])
            self.assertEqual(r["ends"][-1][0], 0, r["con"])
            self.check_job(r, f"cp{cp}_lp{lp}")
            self.assertEqual(r["uart"], r["con"])                # UART pin output == debug console
            self.assertEqual(r["con"][0], "VZP1 ROM rc=00000001 boot %08x" % len(self.app))
            self.assertEqual(r["boots"], [(1, r["boots"][0][1])])
            REC[f"e2e_cp{cp}_lp{lp}"] = dict(chip_cycles=r["ends"][-1][1], engine_cycles=r["status"][1],
                                             engine_status=r["status"][0], qmv_beats=r["status"][3],
                                             link_requests_cpu_side=r["status"][5], fpga_link_requests=r["link"]["n_req"],
                                             bit_exact=True, firmware_bytes=4 * len(self.app),
                                             boot_rom_bytes=4 * len(self.rom))

    def test_engine_error_interrupt(self):
        """an ATT op (attention unit not built in VZP-1) -> engine error 9 -> error interrupt -> DBG_END 0xA0000009"""
        P = [A.h2_ins("DMAD", a=96), A.h2_ins("ATT", sub=1, ln=8, a=2), A.h2_ins("END")]
        ref = self.mem.copy()
        m = A.seq2_exec(ref, P, self.extb, L=2, DMAX=16, QLIM=QLIM, XU=0)
        self.assertEqual(m["err"], 9)
        r = self.go(prog=P)
        self.assertEqual(r["ends"][-1][0], 0xA0000009)
        self.assertEqual((r["status"][0] >> 2) & 15, 9)
        self.assertEqual(r["status"][4], 1)
        self.assertTrue(np.array_equal(r["res"], ref[16:96]))
        REC["engine_error_interrupt"] = dict(err=9, model_err=m["err"], end_code=hex(r["ends"][-1][0]))

    def test_boot_rom_errors(self):
        for c, code in (("magic", 0xB0000001), ("sum", 0xB0000003)):
            r = self.go(corrupt=c)
            self.assertEqual(r["ends"], [(code, r["ends"][0][1])], r["con"])
            self.assertTrue(r["con"][-1].endswith("FAIL %08x" % code))
            REC[f"boot_error_{c}"] = dict(end_code=hex(code), cycles=r["ends"][0][1])

    def test_watchdog_reset(self):
        """the firmware arms the watchdog, kicks it while waiting for the engine, then stops kicking: the watchdog
        resets the chip, the boot ROM reports cause 2 (watchdog), loads the firmware again and the job runs again"""
        r = self.go(wdt=60000, extra=["+NEND=2", "+MAXCYC=600000"])
        self.assertEqual([c for c, _ in r["boots"]], [1, 2])
        self.assertEqual(r["con"][2], "VZP1 ROM rc=00000002 boot %08x" % len(self.app))
        self.assertEqual([c for c, _ in r["ends"]], [0, 0])
        self.check_job(r, "after watchdog reset")
        REC["watchdog_reset"] = dict(boots=r["boots"], ends=r["ends"])

    def test_software_reset(self):
        r = self.go(flags=1, extra=["+NCON=3"])
        self.assertEqual([c for c, _ in r["boots"]], [1, 8])
        self.assertEqual(r["con"][2], "VZP1 ROM rc=00000008 boot %08x" % len(self.app))
        REC["software_reset"] = dict(boots=r["boots"])

    def test_jtag_debug_mbist_reset(self):
        """JTAG: halt, IDCODE / debug ID / reset cause, system-bus reads and writes (link ID, RAM, DBG_SCRATCH = UART
        divider the ROM then uses); after the job: halt, MBIST on both macro groups (pass), debugger system reset
        (cause 4), second boot and job, bit-exact again"""
        r = self.go(extra=["+JTAG=1", "+NEND=2", "+MAXCYC=900000"])
        self.assertEqual([c for c, _ in r["boots"]], [1, 4])
        self.assertEqual(sum(1 for j in r["jtag"] if j.startswith("ok")), 6, r["jtag"])
        mb = int(next(ln for ln in r["stdout"].splitlines() if ln.startswith("MBIST")).split("=")[1], 16)
        self.assertEqual(mb & 0x37, 0x32, hex(mb))               # done, no fail, groups 0 + 1
        self.assertEqual(r["con"][2], "VZP1 ROM rc=00000004 boot %08x" % len(self.app))
        self.assertEqual([c for c, _ in r["ends"]], [0, 0])
        self.check_job(r, "after debugger reset")
        REC["jtag_debug_mbist_reset"] = dict(jtag=r["jtag"], mbist_status=hex(mb), boots=r["boots"])

    def test_mbist_faults_and_ecc(self):
        """stuck-at faults injected in the engine program-memory macro (word 40, unused by the program) and in the RAM
        macro (word 2 = third instruction of the firmware, data bit 0, stuck at the complement of the firmware's bit): MBIST fails (both groups); after the
        reboot the firmware runs from the faulty RAM word, SECDED corrects every read of it, the job is still
        bit-exact and the ECC corrected counter is > 0"""
        bit = (self.app[2] & 1) ^ 1
        r = self.go(extra=["+JTAG=1", "+NEND=2", "+MAXCYC=900000", "+MBF=3", f"+MBFV={bit}"])
        mb = int(next(ln for ln in r["stdout"].splitlines() if ln.startswith("MBIST")).split("=")[1], 16)
        self.assertEqual(mb & 0x7, 0x6, hex(mb))                 # done + fail
        self.assertIn((mb >> 16) & 0x7FF, (2, 40))              # first failing address
        self.assertEqual([c for c, _ in r["ends"]], [0, 0])
        self.check_job(r, "faulty RAM bit")
        self.assertGreater(r["status"][6], 0)                    # ECC corrected reads
        self.assertEqual(r["status"][7], 0)                      # none uncorrectable
        REC["mbist_faults_and_ecc"] = dict(mbist_status=hex(mb), fail_addr=(mb >> 16) & 0x7FF,
                                           ecc_corrected=r["status"][6], ecc_uncorrectable=r["status"][7],
                                           codeword_bit=ham_pos(0))

    def test_fpga_prototype_top(self):
        """the FPGA prototype top (fpga/vzp1_fpga_top.sv: chip core + link endpoint + inferred companion RAM, FPGA SRAM
        stand-ins) runs the same job from its initialised RAM: LED 'done, code 0', no link error, results bit-exact.
        Simulation of the FPGA build, not an FPGA run."""
        fm = S.fpga_image(self.app, self.prog, self.mem[:112], 0, 16, 80, self.extb)
        mh = os.path.join(self.tmp, "fpga_mem.hex")
        S.write_hex(mh, fm)
        exe = S.compile_fpga_tb(self.tmp, mh)
        a = S.RES_OFF // 4
        n = (S.EXT_OFF + len(self.extb)) // 4 - a
        dh = os.path.join(self.tmp, "fdump.hex")
        import subprocess
        p = subprocess.run([exe, f"+ROM={self.rom_hex}", f"+DUMP={dh}", f"+DUMPA={a}", f"+DUMPN={n}"],
                           capture_output=True, text=True, timeout=1800)
        ln = next(x for x in p.stdout.splitlines() if x.startswith("FPGAEND"))
        led = int(ln.split("led=")[1].split()[0], 16)
        self.assertEqual(led, 0x03, ln)
        self.assertIn("link_err=0", ln)
        d = np.array([int(x, 16) for x in open(dh).read().split()], np.uint32)
        e = (S.EXT_OFF + self.ro) // 4 - a
        self.assertTrue(np.array_equal(d[:80], self.ref[16:96]))
        self.assertTrue(np.array_equal(d[e:e + self.M], self.dmaw))
        REC["fpga_prototype_top_sim"] = dict(label="HDL-SIM of the FPGA build (not an FPGA run)", line=ln,
                                             bit_exact=True)

    def test_ham_pos(self):
        self.assertEqual([ham_pos(k) for k in range(5)], [3, 5, 6, 7, 9])


if __name__ == "__main__":
    unittest.main()
