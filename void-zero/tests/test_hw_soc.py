#!/usr/bin/env python3
"""VOID ZERO PROCESSOR SoC v0 (hardware/void_zero_processor/rtl/vz_soc_top.sv), HDL simulation (Verilator).
The control CPU (vz_rv32_core) boots firmware compiled by clang for rv32i from the boot ROM, reads a job from the boot
flash, powers the EXISTING compute cluster up (rtl/vz_multi_engine2.sv behind rtl/vz_mesh_host_axil.sv, 3 engines on a
2 x 2 mesh) and drives it. Labels: HDL-SIM, cycles only, no frequency, not hardware.

  * job = the tensor-parallel QMV + engine-to-engine gather + SiLU of tests/test_rtl_mesh_host_axil.py: results equal
    the single-engine device model bit for bit; DONE interrupts handled by the firmware;
  * thermal: the sensor crosses T_WARN during the job -> throttling (fewer cluster cycles), interrupt, still bit-exact;
    crossing T_CRIT -> the critical trip pin rises and the cluster clock stops;
  * ECC: one flipped bit in a firmware variable is corrected (interrupt counted, value intact); two flipped bits give an
    uncorrectable word -> load access fault -> trap counted, firmware continues;
  * a corrupted job image is refused at boot (checksum).
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HW = os.path.join(ROOT, "hardware", "void_zero_processor")
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(HW, "tools"))
import vz_a5 as A  # noqa: E402
import vz_multi as MU  # noqa: E402
import vz_vpu as V  # noqa: E402
import vz_soc_sim as S  # noqa: E402
from test_rtl_a5 import rand_q4  # noqa: E402

HAVE = all(shutil.which(t) for t in ("verilator", "clang", "ld.lld", "llvm-objcopy"))
TMP = tempfile.mkdtemp(prefix="hwsoc_")
REC = {}


@unittest.skipUnless(HAVE, "verilator / clang / ld.lld / llvm-objcopy not installed")
class TestSoc(unittest.TestCase):
    AW, L, DMAX = 16, 16, 256

    @classmethod
    def setUpClass(cls):
        cls.exe = S.compile_soc(TMP, AW=cls.AW, L=cls.L, DMAX=cls.DMAX)
        cls.rom, cls.code_bytes = S.build_firmware(TMP)
        rng = np.random.default_rng(3)
        cls.M, cls.K = 96, 256
        cls.codes, cls.meta = rand_q4(rng, cls.M, cls.K)
        img = A.ExtImage()
        cls.coff, cls.moff = img.add(cls.codes), img.add(cls.meta)
        cls.ext = os.path.join(TMP, "ext.bin")
        img.write(cls.ext)
        cls.extb = A.read_bytes(cls.ext)
        cls.x = rng.standard_normal(cls.K).astype(np.float32)
        M, K, G, rows = cls.M, cls.K, cls.K // 64, 32
        xw = cls.x.view(np.uint32)
        ref = np.zeros(1 << cls.AW, np.uint32)
        ref[1000:1000 + K] = xw
        ref[100:111] = A.qmv_desc(cls.coff, cls.moff, M, K, 1000, 2000, blk=32)
        prog_ref = [A.h2_ins("QMVD", a=100), A.h2_ins("VPU", sub=V.VOP["SILU"], ln=M, a=2000, d=3000), A.h2_ins("END")]
        assert A.seq2_exec(ref, prog_ref, cls.extb, L=cls.L, DMAX=cls.DMAX)["err"] == "done"
        cls.ref = ref
        h = MU.Host()
        for e in range(3):
            h.write(e, 1000, xw, two=True)
            h.write(e, 100, A.qmv_desc(cls.coff + e * rows * G * 32, cls.moff + e * rows * G * 4, rows, K, 1000,
                                       2000, blk=32))
            h.program(e, [A.h2_ins("QMVD", a=100), A.h2_ins("END")])
        for e in range(3):
            h.start(e)
        h.wait(MU.DONE, 3)
        h.copym(1, 2000, rows, [0], 2000 + rows, tag=1)
        h.copy(2, 2000, rows, 0, 2000 + 2 * rows, tag=2)
        h.wait(MU.CDONE, 2)
        h.poll_rx(0, 2 * rows)
        h.program(0, [A.h2_ins("VPU", sub=V.VOP["SILU"], ln=M, a=2000, d=3000), A.h2_ins("END")], base=8)
        h.start(0, pc=8)
        h.wait(MU.DONE, 4)
        h.read(0, 3000, M, tag=7)
        h.read(0, 2000, M, tag=8)
        h.wait(MU.RDATA, 2 * M)
        cls.host = h
        cls.flash = os.path.join(TMP, "flash.hex")
        S.flash_image(h, cls.flash)

    @classmethod
    def tearDownClass(cls):
        p = os.path.join(HW, "results", "soc_sim.json")
        REC["label"] = ("HDL-SIM (Verilator): hardware/void_zero_processor/rtl/vz_soc_top.sv = vz_rv32_core + "
                        "existing rtl/vz_mesh_host_axil.sv + rtl/vz_multi_engine2.sv (2 x 2, 3 engines); firmware by "
                        "clang rv32i; cycles only, no frequency, not hardware")
        REC["firmware_code_bytes"] = cls.code_bytes
        with open(p, "w") as f:
            json.dump(REC, f, indent=1)
        shutil.rmtree(TMP, True)

    def check_bitexact(self, rx):
        M = self.M
        got = {(f["tag"], f["addr"]): f["d1"] for _, f in rx if f["cmd"] == MU.RDATA}
        y = np.array([got[(8, 2000 + i)] for i in range(M)], np.uint32)
        out = np.array([got[(7, 3000 + i)] for i in range(M)], np.uint32)
        self.assertTrue(np.array_equal(y, self.ref[2000:2000 + M]))
        self.assertTrue(np.array_equal(out, self.ref[3000:3000 + M]))
        dones = [f for _, f in rx if f["cmd"] == MU.DONE]
        self.assertEqual(len(dones), 4)
        self.assertTrue(all(f["d0"] == 0 for f in dones))

    def test_1_boot_and_run_job(self):
        rx, res, se, so = S.run_soc(self.exe, self.rom, self.flash, self.ext)
        self.assertIn("VOID ZERO boot", so)
        self.assertIn("cluster up", so)
        self.assertEqual(se["code"], 0, so[-2000:])
        self.assertEqual(se["maxcyc_hit"], 0)
        self.assertEqual(res["timeout"], 0)
        self.assertEqual(res["dropped"], 0)
        self.assertEqual(res["faults"], 0)
        self.assertLessEqual(res["max_outstanding"], 64)
        self.assertGreaterEqual(res["done_irq"], 1)
        self.assertEqual(res["canary"], 0x5A5A1234)
        self.check_bitexact(rx)
        REC["job"] = dict(bit_exact_vs_single_engine=True, soc_cycles=se["cycles"], job_cycles=res["job_cycles"],
                          cluster_cycles=res["cl_cycles"], flits_received=res["received"], done_interrupts=res["done_irq"],
                          cpu_traps=se["traps"], max_outstanding=res["max_outstanding"])
        self.__class__.base_cycles = res["job_cycles"]

    def test_2_thermal_throttle_and_trip(self):
        rx, res, se, so = S.run_soc(self.exe, self.rom, self.flash, self.ext,
                                    ["+TEMP0=60", "+TEMP1=90", "+TEMPAT=3000", "+TEMPBACK=400000"])
        self.assertEqual(se["code"], 0, so[-2000:])
        self.assertEqual(res["timeout"], 0)
        self.assertGreaterEqual(res["therm_events"], 1)
        self.check_bitexact(rx)
        base = getattr(self.__class__, "base_cycles", None)
        rec = dict(throttle_from_cycle=3000, warn_c=85, temp_c=90, bit_exact=True, job_cycles=res["job_cycles"],
                   cluster_cycles=res["cl_cycles"], interrupts=se["interrupts"])
        if base:
            self.assertGreater(res["job_cycles"], base)
            rec["slowdown_vs_cool"] = round(res["job_cycles"] / base, 3)
        REC["thermal_throttle"] = rec
        rx, res, se, so = S.run_soc(self.exe, self.rom, self.flash, self.ext,
                                    ["+TEMP0=60", "+TEMP1=110", "+TEMPAT=20000", "+MAXCYC=600000"])
        self.assertGreater(se["trip_cycle"], 20000)
        self.assertLess(se["trip_cycle"], 20010)
        self.assertEqual(se["maxcyc_hit"], 1)            # cluster stopped: the job cannot finish
        REC["thermal_trip"] = dict(sensor_crosses_105c_at=20000, trip_pin_cycle=se["trip_cycle"],
                                   job_finished=False, cluster_clock_stopped=True)

    def test_3_ecc(self):
        # the variable 'canary' is in .bss; its word address in the SRAM comes from the linker map (symbol table)
        import subprocess
        out = subprocess.run(["llvm-nm", os.path.join(TMP, "fw.elf")], capture_output=True, text=True).stdout
        addr = next(int(ln.split()[0], 16) for ln in out.splitlines() if ln.endswith(" canary"))
        word = (addr - 0x10000000) // 4
        rx, res, se, so = S.run_soc(self.exe, self.rom, self.flash, self.ext,
                                    ["+ECCAT=150000", f"+ECCADDR={word}", "+ECCMLO=8"])
        self.assertEqual(se["code"], 0, so[-2000:])
        self.assertEqual(res["canary"], 0x5A5A1234)
        # repaired either by the patrol scrubber (SCRUB = 1, silent) or on the firmware's own read (interrupt)
        self.assertGreaterEqual(res["ram_scrubbed"] + res["ecc_corrected"], 1)
        self.assertEqual(res["ram_uncorrectable"], 0)
        self.assertEqual(res["faults"], 0)
        self.check_bitexact(rx)
        REC["ecc_single_bit"] = dict(repaired_by_scrubber=res["ram_scrubbed"], corrected_read_interrupts=res["ecc_corrected"],
                                     value_intact=True, job_bit_exact=True)
        rx, res, se, so = S.run_soc(self.exe, self.rom, self.flash, self.ext,
                                    ["+ECCAT=150000", f"+ECCADDR={word}", "+ECCMLO=24"])
        self.assertEqual(se["code"], 0, so[-2000:])
        self.assertGreaterEqual(res["ecc_uncorrectable"], 1)
        self.assertEqual(res["faults"], 1)
        self.check_bitexact(rx)
        self.assertEqual(res["ram_scrubbed"], 0)          # an uncorrectable word is never written back
        REC["ecc_double_bit"] = dict(uncorrectable_interrupts=res["ecc_uncorrectable"], load_access_faults=res["faults"],
                                     firmware_continued=True, job_bit_exact=True)

    def test_4_bad_image_refused(self):
        bad = os.path.join(TMP, "bad.hex")
        S.flash_image(self.host, bad, corrupt=True)
        rx, res, se, so = S.run_soc(self.exe, self.rom, bad, self.ext, ["+MAXCYC=2000000"])
        self.assertEqual(se["code"], 0xBAD00002)
        self.assertEqual(rx, [])
        REC["bad_image"] = dict(refused=True, code=hex(se["code"]), cluster_started=False)


if __name__ == "__main__":
    unittest.main()
