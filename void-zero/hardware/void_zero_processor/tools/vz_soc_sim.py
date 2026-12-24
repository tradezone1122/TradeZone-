#!/usr/bin/env python3
"""Build and run the VOID ZERO PROCESSOR SoC v0 simulation: firmware (clang rv32i), boot flash job image (a
tools/vz_multi.py Host script), Verilator build of rtl/vz_soc_top.sv + the existing rtl/ cluster. Used by
tests/test_hw_soc.py. HDL-SIM only."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HW))
RTL = os.path.join(ROOT, "rtl")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_multi as MU  # noqa: E402

MAGIC = 0x565A4254
SOC_SRCS = ["vz_rv32_core.sv", "vz_soc_small.sv", "vz_soc_top.sv"]


def build_firmware(out_dir):
    """returns (ROM hex path, code bytes)"""
    fw = os.path.join(HW, "fw")
    cf = ["--target=riscv32", "-march=rv32i_zicsr", "-mabi=ilp32"]
    o1, o2, elf, binf = (os.path.join(out_dir, n) for n in ("crt0.o", "main.o", "fw.elf", "fw.bin"))
    subprocess.run(["clang"] + cf + ["-c", os.path.join(fw, "crt0.S"), "-o", o1], check=True)
    subprocess.run(["clang"] + cf + ["-O2", "-ffreestanding", "-nostdlib", "-fno-builtin", "-fno-pic", "-Wall",
                                     "-Werror", "-c", os.path.join(fw, "main.c"), "-o", o2], check=True)
    subprocess.run(["ld.lld", "-T", os.path.join(fw, "link.ld"), o1, o2, "-o", elf], check=True)
    subprocess.run(["llvm-objcopy", "-O", "binary", "--only-section=.text", elf, binf], check=True)
    b = open(binf, "rb").read()
    b += b"\0" * (-len(b) % 4)
    hx = os.path.join(out_dir, "rom.hex")
    with open(hx, "w") as f:
        for k in range(0, len(b), 4):
            f.write(f"{int.from_bytes(b[k:k + 4], 'little'):08x}\n")
    return hx, len(b)


def flash_image(host, path, maxcyc=20000000, corrupt=False):
    ops = []
    for op, a in host.ops:
        ops += [op] + [(a >> (32 * k)) & 0xFFFFFFFF for k in range(4)]
    words = [MAGIC, 1, len(host.ops), sum(ops) & 0xFFFFFFFF, maxcyc] + ops
    if corrupt:
        words[5 + 2] ^= 1
    with open(path, "w") as f:
        for w in words:
            f.write(f"{w:08x}\n")


def compile_soc(out_dir, X=2, Y=2, AW=16, L=16, DMAX=256, IAW=9, QACT_AW=5, QWDW=256, DDW=32):
    hw_rtl = os.path.join(HW, "rtl")
    srcs = [os.path.join(RTL, s) for s in MU.SRCS + ["vz_mesh_host_axil.sv", "vz_ecc_secded.sv", "vz_mem_ecc.sv"]]
    srcs += [os.path.join(hw_rtl, s) for s in SOC_SRCS] + [os.path.join(RTL, "tb", "axi_mem_file.sv"),
                                                          os.path.join(hw_rtl, "tb", "tb_soc.sv")]
    seen, uniq = set(), []
    for s in srcs:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    subprocess.run(["verilator", "--binary", "--timing", "-j", "4", "-O3", "-Wno-fatal", "-Wno-lint", "-Wno-style",
                    "-Wno-TIMESCALEMOD", "-I" + RTL, "--top-module", "tb_soc", f"-GX={X}", f"-GY={Y}", f"-GAW={AW}",
                    f"-GL={L}", f"-GDMAX={DMAX}", f"-GIAW={IAW}", f"-GQACT_AW={QACT_AW}", f"-GQWDW={QWDW}",
                    f"-GDDW={DDW}", "-Mdir", os.path.join(out_dir, "obj"), "-o", "sim"] + uniq,
                   check=True, capture_output=True, text=True)
    return os.path.join(out_dir, "obj", "sim")


def run_soc(exe, rom_hex, flash_hex, ext_path, extra=(), timeout=3600):
    """returns (received flits [(cycle, fields)], RESULT dict from the firmware, SOCEND dict, stdout)"""
    tmp = tempfile.mkdtemp(prefix="socr_")
    try:
        lg = os.path.join(tmp, "log.txt")
        p = subprocess.run([exe, f"+ROM={rom_hex}", f"+FLASH={flash_hex}", f"+LOG={lg}", f"+EXT={ext_path}",
                            f"+EXTSIZE={os.path.getsize(ext_path)}"] + list(extra),
                           capture_output=True, text=True, timeout=timeout)
        end = next((ln for ln in p.stdout.splitlines() if ln.startswith("SOCEND")), None)
        if end is None:
            raise RuntimeError("SoC simulation failed:\n" + p.stdout[-3000:] + p.stderr[-3000:])
        se = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", end)}
        res_ln = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")), "")
        res = {k: int(v, 16) for k, v in re.findall(r"(\w+)=([0-9a-f]{8})", res_ln)}
        with open(lg) as f:
            rx = [(int(c), MU.fields(int(h, 16))) for c, h in (ln.split() for ln in f if ln.strip())]
        return rx, res, se, p.stdout
    finally:
        shutil.rmtree(tmp, True)
