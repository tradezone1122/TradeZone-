#!/usr/bin/env python3
"""VZP-1 chip simulation harness (HDL-SIM, Verilator): builds the boot ROM and the firmware application
(hardware/void_zero_processor/fw/vzp1, clang rv32i), the FPGA companion memory image (boot image at 0, job descriptor
at JOB_OFF, VZX-H program + engine data, the engine's external image for weights / DMA at EXT_OFF) and the chip-level
testbench (hardware/void_zero_processor/rtl/tb/tb_vzp1_top.sv); runs it and parses the output.
Used by tests/test_hw_vzp1_soc.py. No timing claims: cycle counts are simulation cycles of this RTL."""
import os
import re
import subprocess
import tempfile

import numpy as np

import vzp1_srcs

ROOT = vzp1_srcs.ROOT
HW = vzp1_srcs.HW
FW = os.path.join(ROOT, "hardware", "void_zero_processor", "fw", "vzp1")
MAW = 16                                     # FPGA memory words (tb_vzp1_top.sv)
JOB_OFF = 0x8000
PROG_OFF = 0x8100
DATA_OFF = 0x8800
RES_OFF = 0x9000
EXT_OFF = 0x10000
BOOT_MAGIC, JOB_MAGIC = 0x31425A56, 0x314A5A56
CF = ["--target=riscv32", "-march=rv32i_zicsr", "-mabi=ilp32"]
CC = ["clang"] + CF + ["-Os", "-ffreestanding", "-nostdlib", "-fno-builtin", "-fno-pic", "-Wall", "-Werror"]


def _words(path):
    b = open(path, "rb").read()
    b += b"\0" * (-len(b) % 4)
    return [int.from_bytes(b[k:k + 4], "little") for k in range(0, len(b), 4)]


def build_firmware(out):
    """returns (boot ROM hex path, ROM words, application words)"""
    def run(*a):
        subprocess.run(list(a), check=True, cwd=FW)
    o = lambda n: os.path.join(out, n)  # noqa: E731
    run("clang", *CF, "-c", "crt0_rom.S", "-o", o("r0.o"))
    run(*CC, "-c", "rom.c", "-o", o("r1.o"))
    run("ld.lld", "-T", "rom.ld", o("r0.o"), o("r1.o"), "-o", o("rom.elf"))
    run("clang", *CF, "-c", "crt0_app.S", "-o", o("a0.o"))
    run(*CC, "-c", "app.c", "-o", o("a1.o"))
    run("ld.lld", "-T", "app.ld", o("a0.o"), o("a1.o"), "-o", o("app.elf"))
    run("llvm-objcopy", "-O", "binary", o("rom.elf"), o("rom.bin"))
    run("llvm-objcopy", "-O", "binary", o("app.elf"), o("app.bin"))
    rom, app = _words(o("rom.bin")), _words(o("app.bin"))
    with open(o("rom.hex"), "w") as f:
        f.write("".join(f"{w:08x}\n" for w in rom))
    return o("rom.hex"), rom, app


def compile_tb(out):
    srcs = vzp1_srcs.srcs(sim=True) + [os.path.join(HW, "vzp1_link_fpga.sv"), os.path.join(HW, "tb", "tb_vzp1_top.sv")]
    subprocess.run(["verilator", "--binary", "--timing", "-j", "4", "-O2", "-Wno-fatal", "-Wno-lint", "-Wno-style",
                    "-Wno-TIMESCALEMOD", "-I" + os.path.join(ROOT, "rtl"), "--top-module", "tb_vzp1_top",
                    "-Mdir", os.path.join(out, "obj"), "-o", "sim"] + srcs, check=True, capture_output=True, text=True)
    return os.path.join(out, "obj", "sim")


def fpga_image(app, prog, data, data_eng, res_eng, res_n, ext_bytes, start_pc=0, wdt=0, flags=0, corrupt=None):
    """FPGA memory (list of words). prog: 128-bit instructions; data: words loaded into the engine at data_eng;
    ext_bytes: the engine's external image (weights / DMA), placed at EXT_OFF = W_BASE = D_BASE.
    corrupt: 'magic' / 'sum' to damage the boot header (boot ROM error paths)."""
    mem = np.zeros(1 << MAW, np.uint32)
    hdr = [BOOT_MAGIC, len(app), 0, 0, sum(app) & 0xFFFFFFFF]
    if corrupt == "magic":
        hdr[0] ^= 1
    if corrupt == "sum":
        hdr[4] ^= 1
    mem[0:5] = hdr
    mem[8:8 + len(app)] = app
    job = [JOB_MAGIC, len(prog), PROG_OFF, data_eng, len(data), DATA_OFF, EXT_OFF, EXT_OFF, start_pc, res_eng, res_n,
           RES_OFF, wdt, flags]
    mem[JOB_OFF // 4:JOB_OFF // 4 + len(job)] = job
    for i, ins in enumerate(prog):
        for k in range(4):
            mem[PROG_OFF // 4 + 4 * i + k] = (ins >> (32 * k)) & 0xFFFFFFFF
    assert PROG_OFF + 16 * len(prog) <= DATA_OFF and DATA_OFF + 4 * len(data) <= RES_OFF
    mem[DATA_OFF // 4:DATA_OFF // 4 + len(data)] = data
    eb = bytes(ext_bytes) + b"\0" * (-len(ext_bytes) % 4)
    assert EXT_OFF + len(eb) <= 4 << MAW
    mem[EXT_OFF // 4:EXT_OFF // 4 + len(eb) // 4] = np.frombuffer(eb, "<u4")
    return mem


def run(exe, rom_hex, mem, dump_a, dump_n, extra=(), timeout=1800):
    """returns dict: ends [(code, cyc)], boots [(cause, cyc)], uart / con lines, tbend, link, jtag lines, dump words"""
    tmp = tempfile.mkdtemp(prefix="vzp1s_")
    mh, dh = os.path.join(tmp, "mem.hex"), os.path.join(tmp, "dump.hex")
    with open(mh, "w") as f:
        f.write("".join(f"{int(w):08x}\n" for w in mem))
    p = subprocess.run([exe, f"+ROM={rom_hex}", f"+MEM={mh}", f"+DUMP={dh}", f"+DUMPA={dump_a}", f"+DUMPN={dump_n}"]
                       + list(extra), capture_output=True, text=True, timeout=timeout)
    out = p.stdout
    tb = re.search(r"TBEND ends=(\d+) errors=(\d+) cyc=(\d+) boots=(\d+)", out)
    if tb is None:
        raise RuntimeError("VZP-1 simulation failed:\n" + out[-3000:] + p.stderr[-3000:])
    r = dict(stdout=out, ends=[(int(c, 16), int(n)) for c, n in re.findall(r"VZEND \d+ code=([0-9a-f]+) cyc=(\d+)", out)],
             boots=[(int(c, 16), int(n)) for c, n in re.findall(r"BOOT \d+ cause=([0-9a-f]+) cyc=(\d+)", out)],
             uart=re.findall(r"^UART (.*)$", out, re.M), con=re.findall(r"^CON (.*)$", out, re.M),
             jtag=re.findall(r"^JTAG (.*)$", out, re.M), fails=re.findall(r"^FAIL (.*)$", out, re.M),
             traps=re.findall(r"^TRAP (.*)$", out, re.M),
             tb_errors=int(tb.group(2)), cycles=int(tb.group(3)), n_boots=int(tb.group(4)),
             link=dict(zip(("n_req", "n_err"), map(int, re.search(r"LINK n_req=(\d+) n_err=(\d+)", out).groups()))))
    r["dump"] = np.array([int(x, 16) for x in open(dh).read().split()], np.uint32) if dump_n else None
    for f in (mh, dh):
        if os.path.exists(f):
            os.remove(f)
    os.rmdir(tmp)
    return r


def compile_fpga_tb(out, mem_hex):
    """FPGA prototype top (fpga/vzp1_fpga_top.sv + fpga/vzp1_fpga_sram.sv instead of the macro models)"""
    fp = os.path.join(ROOT, "hardware", "void_zero_processor", "fpga")
    srcs = vzp1_srcs.srcs(sim=False) + [os.path.join(HW, "vzp1_link_fpga.sv")] + \
        [os.path.join(fp, f) for f in ("vzp1_fpga_sram.sv", "vzp1_fpga_top.sv", "tb_vzp1_fpga.sv")]
    subprocess.run(["verilator", "--binary", "--timing", "-j", "4", "-O2", "-Wno-fatal", "-Wno-lint", "-Wno-style",
                    "-Wno-TIMESCALEMOD", "-I" + os.path.join(ROOT, "rtl"), "--top-module", "tb_vzp1_fpga",
                    f'-GMEM_HEX="{mem_hex}"', "-Mdir", os.path.join(out, "fobj"), "-o", "sim"] + srcs,
                   check=True, capture_output=True, text=True)
    return os.path.join(out, "fobj", "sim")


def write_hex(path, mem):
    with open(path, "w") as f:
        f.write("".join(f"{int(w):08x}\n" for w in mem))
