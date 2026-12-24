#!/usr/bin/env python3
"""VOID ZERO PROCESSOR control core (hardware/void_zero_processor/rtl/vz_rv32_core.sv) checked in lock step against the
independent Python instruction-set model (hardware/void_zero_processor/tools/rv32_iss.py).
Labels: HDL-SIM (Verilator), cycles only, no frequency, not hardware.

  * random programs (ALU, loads / stores of every width, misaligned accesses, access faults, branches, JAL / JALR,
    CSR ops, illegal instructions, ECALL / EBREAK, external interrupts raised and cleared by the program) under random
    bus wait states: every retired instruction and every trap must match the model (pc, rd, value, cause);
  * a C program compiled by clang for rv32i (sort + checksum) runs to the same result as the model.
"""
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HW = os.path.join(ROOT, "hardware", "void_zero_processor")
sys.path.insert(0, os.path.join(HW, "tools"))
import rv32_asm as A  # noqa: E402
from rv32_iss import ISS  # noqa: E402

HAVE = shutil.which("verilator") is not None
HAVE_CC = all(shutil.which(t) for t in ("clang", "ld.lld", "llvm-objcopy"))
TMP = tempfile.mkdtemp(prefix="hwcore_")
REC = {}
HANDLER, DATA = 0x4000, 0x8000


class MIss(ISS):
    """the testbench's MMIO: 0xF0000000 irq level, 0xF0000004 end; 0xE....... access fault"""
    def __init__(self, mem):
        super().__init__(mem, 0, mem_err=lambda a: (a >> 28) == 0xE)
        self.irq, self.end = 0, False

    def wr(self, a, n, v):
        if a >> 28 == 0xF:
            if a & 15 == 0:
                self.irq = v & 1
            elif a & 15 == 4:
                self.end = True
            return
        super().wr(a, n, v)

    def rd(self, a, n):
        return 0 if a >> 28 == 0xF else super().rd(a, n)


def handler():
    # x27 scratch; interrupts: clear the irq line (store to 0xF0000000 through x30); exceptions: skip the instruction
    h = [A.csr("csrrs", 27, 0, 0x342), A.b("blt", 27, 0, 20),
         A.csr("csrrs", 27, 0, 0x341), A.i("addi", 27, 27, 4), A.csr("csrrw", 0, 27, 0x341), A.MRET,
         A.s("sw", 0, 30, 0), A.MRET]
    return h


def random_program(rng, n=600):
    p = []
    p += A.li(31, DATA) + A.li(30, 0xF0000000) + A.li(29, 0xE0000000) + A.li(27, HANDLER)
    p += [A.csr("csrrw", 0, 27, 0x305)] + A.li(27, 1 << 11) + [A.csr("csrrs", 0, 27, 0x304), A.csr("csrrsi", 0, 8, 0x300)]
    for k in range(1, 27):
        p += A.li(k, rng.getrandbits(32))
    regs = list(range(0, 27))
    pick = lambda: rng.choice(regs)  # noqa: E731
    while len(p) < n:
        c = rng.random()
        if c < 0.30:
            p.append(A.r(rng.choice(list(A.ALU)), pick(), pick(), pick()))
        elif c < 0.45:
            op = rng.choice(list(A.ALUI) + list(A.SHI))
            p.append(A.i(op, pick(), pick(), rng.randrange(-2048, 2048) if op in A.ALUI else rng.randrange(32)))
        elif c < 0.50:
            p.append(A.u(rng.choice(["lui", "auipc"]), pick(), rng.getrandbits(20)))
        elif c < 0.62:
            off = rng.randrange(0, 1024) & (~3 if rng.random() < 0.85 else ~0)
            p.append(A.i(rng.choice(list(A.LD)), pick(), 31, off))
        elif c < 0.72:
            off = rng.randrange(0, 1024) & (~3 if rng.random() < 0.85 else ~0)
            p.append(A.s(rng.choice(list(A.ST)), pick(), 31, off))
        elif c < 0.80:
            k = rng.randrange(1, 4)
            p.append(A.b(rng.choice(list(A.BR)), pick(), pick(), 4 * (k + 1)))
            p += [A.r("add", pick(), pick(), pick()) for _ in range(k)]
        elif c < 0.83:
            p += [A.jal(pick(), 8), A.r("xor", pick(), pick(), pick())]
        elif c < 0.86:
            rd = rng.choice(range(1, 27))
            p += [A.u("auipc", 26, 0), A.i("jalr", rd, 26, 12), A.r("or", pick(), pick(), pick())]
        elif c < 0.91:
            cs = rng.choice([0x340, 0x340, 0x343, 0x304, 0xB02, 0xC02, 0xF14, 0x301, 0x344])
            op = rng.choice(list(A.CSR))
            src = rng.randrange(32) if op.endswith("i") else pick()
            if cs == 0x304:               # keep MEIE on: clear-type ops become reads
                op, src = "csrrs", 0
            p.append(A.csr(op, pick(), src, cs))
        elif c < 0.93:
            p.append(rng.choice([A.ECALL, A.EBREAK, A.FENCE, A.WFI, rng.getrandbits(32) | 0x7F if rng.random() < .5
                                 else (rng.getrandbits(25) << 7) | 0x0B]))
        elif c < 0.95:
            p.append(A.i(rng.choice(["lw", "lb"]), pick(), 29, rng.randrange(0, 256) & ~3))   # access fault
        elif c < 0.97:
            p.append(A.s("sw", 0, 29, 0))
        else:
            p += A.li(26, 1) + [A.s("sw", 26, 30, 0), A.r("add", pick(), pick(), pick())]      # raise the irq
    p += [A.s("sw", 0, 30, 4)]
    return p


def image(prog, extra=None):
    mem = bytearray(65536)
    for k, w in enumerate(prog):
        mem[4 * k:4 * k + 4] = w.to_bytes(4, "little")
    for k, w in enumerate(handler()):
        mem[HANDLER + 4 * k:HANDLER + 4 * k + 4] = w.to_bytes(4, "little")
    rnd = random.Random(len(prog))
    for a in range(DATA, DATA + 1100):
        mem[a] = rnd.getrandbits(8)
    if extra:
        for a, bts in extra.items():
            mem[a:a + len(bts)] = bts
    return mem


def write_hex(mem, path):
    with open(path, "w") as f:
        for k in range(0, len(mem), 4):
            f.write(f"{int.from_bytes(mem[k:k + 4], 'little'):08x}\n")


def iss_trace(mem, limit=200000):
    m = MIss(bytearray(mem))
    out = []
    while not m.end and len(out) < limit:
        out.append(m.step(m.irq))
    return out, m


@unittest.skipUnless(HAVE, "verilator not installed")
class TestCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rtl = os.path.join(HW, "rtl")
        subprocess.run(["verilator", "--binary", "--timing", "-j", "4", "-Wno-fatal", "-Wno-lint", "-Wno-style",
                        "--top-module", "tb_rv32_core", os.path.join(rtl, "vz_rv32_core.sv"),
                        os.path.join(rtl, "tb", "tb_rv32_core.sv"), "-Mdir", os.path.join(TMP, "obj"), "-o", "sim"],
                       check=True, capture_output=True, text=True)
        cls.exe = os.path.join(TMP, "obj", "sim")

    @classmethod
    def tearDownClass(cls):
        p = os.path.join(HW, "results", "core_lockstep.json")
        REC["label"] = "HDL-SIM (Verilator) vs Python ISS, lock step per retired instruction / trap; not hardware"
        with open(p, "w") as f:
            json.dump(REC, f, indent=1)
        shutil.rmtree(TMP, True)

    def run_rtl(self, mem, seed=1, wait=0):
        hx, lg = os.path.join(TMP, "m.hex"), os.path.join(TMP, "log.txt")
        write_hex(mem, hx)
        p = subprocess.run([self.exe, f"+MEM={hx}", f"+LOG={lg}", f"+SEED={seed}", f"+WAIT={wait}"],
                           capture_output=True, text=True, timeout=600)
        end = [ln for ln in p.stdout.splitlines() if ln.startswith("END")]
        self.assertTrue(end, p.stdout[-2000:] + p.stderr[-2000:])
        out = []
        with open(lg) as f:
            for ln in f:
                pc, insn, trap, cause, rd, wd = ln.split()
                out.append(dict(pc=int(pc, 16), insn=int(insn, 16), trap=int(trap), cause=int(cause, 16), rd=int(rd),
                                wdata=int(wd, 16)))
        cyc = int(end[0].split("cycles=")[1].split()[0])
        return out, cyc

    def compare(self, rtl, ref):
        self.assertEqual(len(rtl), len(ref), "number of retired instructions / traps differs")
        for k, (g, e) in enumerate(zip(rtl, ref)):
            keys = ("pc", "trap", "cause", "rd", "wdata") + (() if e["trap"] and e["cause"] >> 31 else ("insn",))
            for key in keys:
                if key in e:
                    self.assertEqual(g[key], e[key], f"record {k}: {key} rtl={g[key]:#x} iss={e[key]:#x} ({g}, {e})")

    def test_random_lockstep(self):
        tot = dict(programs=0, records=0, traps=0, interrupts=0, cycles=0)
        for seed in range(12):
            rng = random.Random(seed)
            mem = image(random_program(rng))
            ref, _ = iss_trace(mem)
            rtl, cyc = self.run_rtl(mem, seed=seed + 1, wait=(0, 1, 3, 7)[seed % 4])
            self.compare(rtl, ref)
            tot["programs"] += 1
            tot["records"] += len(ref)
            tot["traps"] += sum(r["trap"] for r in ref)
            tot["interrupts"] += sum(1 for r in ref if r["trap"] and r["cause"] >> 31)
            tot["cycles"] += cyc
        self.assertGreater(tot["interrupts"], 10)
        self.assertGreater(tot["traps"], 100)
        REC["random_lockstep"] = tot

    @unittest.skipUnless(HAVE_CC, "clang / ld.lld / llvm-objcopy not installed")
    def test_compiled_c(self):
        src = os.path.join(TMP, "t.c")
        with open(src, "w") as f:
            f.write(r"""
static unsigned v[64];
static void sort(unsigned *a, int n) { for (int i = 1; i < n; i++) { unsigned k = a[i]; int j = i - 1;
    while (j >= 0 && a[j] > k) { a[j + 1] = a[j]; j--; } a[j + 1] = k; } }
static unsigned crc(const unsigned char *p, int n) { unsigned c = 0xFFFFFFFFu;
    for (int i = 0; i < n; i++) { c ^= p[i]; for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & -(c & 1)); }
    return ~c; }
void _start(void) { unsigned s = 12345; for (int i = 0; i < 64; i++) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; v[i] = s; }
    sort(v, 64); unsigned c = crc((const unsigned char *)v, sizeof v);
    *(volatile unsigned *)0x9000 = c; *(volatile unsigned *)0xF0000004 = 0; for (;;) ; }
""")
        ld = os.path.join(TMP, "t.ld")
        with open(ld, "w") as f:      # code at 0x100 (after a 3-instruction stub that sets sp), data at 0x6000
            f.write("SECTIONS { . = 0x100; .text : { *(.text*) } . = 0x6000; .data : { *(.rodata*) *(.data*) "
                    "*(.sdata*) *(.bss*) *(.sbss*) } }\n")
        elf, binf = os.path.join(TMP, "t.elf"), os.path.join(TMP, "t.bin")
        subprocess.run(["clang", "--target=riscv32", "-march=rv32i", "-mabi=ilp32", "-O2", "-ffreestanding",
                        "-nostdlib", "-fno-builtin", "-c", src, "-o", elf + ".o"], check=True)
        subprocess.run(["ld.lld", "-T", ld, elf + ".o", "-o", elf], check=True)
        subprocess.run(["llvm-objcopy", "-O", "binary", "--only-section=.text", elf, binf], check=True)
        mem = bytearray(65536)
        for k, w in enumerate(A.li(2, 0x7FF0) + [A.jal(0, 0x100 - 8)]):
            mem[4 * k:4 * k + 4] = w.to_bytes(4, "little")
        b = open(binf, "rb").read()
        mem[0x100:0x100 + len(b)] = b
        ref, m = iss_trace(mem)
        rtl, cyc = self.run_rtl(mem, seed=5, wait=2)
        self.compare(rtl, ref)
        want = 0
        v, s = [], 12345
        for _ in range(64):
            s ^= (s << 13) & 0xFFFFFFFF
            s ^= s >> 17
            s ^= (s << 5) & 0xFFFFFFFF
            v.append(s)
        import zlib
        want = zlib.crc32(b"".join(x.to_bytes(4, "little") for x in sorted(v)))
        self.assertEqual(m.rd(0x9000, 4), want)
        REC["compiled_c"] = dict(instructions=len(ref), cycles=cyc, result_matches_python=True)


if __name__ == "__main__":
    unittest.main()
