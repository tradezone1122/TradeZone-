#!/usr/bin/env python3
"""Reference instruction-set model of the VOID ZERO control core (rtl/vz_rv32_core.sv): RV32I + the machine-mode CSR
subset the core implements. Written independently of the RTL from the RISC-V unprivileged / privileged specifications'
instruction semantics; used to check the RTL in lock step (one record per retired instruction or trap).
mcycle is not modelled (cycle counts differ by design); programs compared in lock step must not read it.
"""
M32 = 0xFFFFFFFF


def sx(v, bits):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


class ISS:
    def __init__(self, mem, pc=0, mem_err=None):
        """mem: dict-like word store (byte address // 4 -> word) or bytearray; mem_err(addr) -> True = access fault"""
        self.m = mem
        self.err = mem_err or (lambda a: False)
        self.pc, self.x = pc, [0] * 32
        self.mie_b = self.mpie = self.meie = 0
        self.mtvec = self.mepc = self.mcause = self.mscratch = self.mtval = 0
        self.minstret = 0

    # memory (little endian bytes in a bytearray)
    def rd(self, a, n):
        return int.from_bytes(self.m[a:a + n], "little")

    def wr(self, a, n, v):
        self.m[a:a + n] = (v & ((1 << (8 * n)) - 1)).to_bytes(n, "little")

    def csr_read(self, c, irq):
        t = {0x300: (3 << 11) | (self.mpie << 7) | (self.mie_b << 3), 0x301: 0x40000100, 0x304: self.meie << 11,
             0x305: self.mtvec, 0x340: self.mscratch, 0x341: self.mepc, 0x342: self.mcause, 0x343: self.mtval,
             0x344: irq << 11, 0xB02: self.minstret & M32, 0xC02: self.minstret & M32,
             0xB82: self.minstret >> 32, 0xC82: self.minstret >> 32, 0xF14: 0, 0xF11: 0, 0xF12: 0, 0xF13: 0}
        return t.get(c)

    def csr_write(self, c, v):
        if c == 0x300:
            self.mie_b, self.mpie = v >> 3 & 1, v >> 7 & 1
        elif c == 0x304:
            self.meie = v >> 11 & 1
        elif c == 0x305:
            self.mtvec = v & ~3 & M32
        elif c == 0x340:
            self.mscratch = v
        elif c == 0x341:
            self.mepc = v & ~3 & M32
        elif c == 0x342:
            self.mcause = v
        elif c == 0x343:
            self.mtval = v
        elif c == 0xB02:
            self.minstret = (self.minstret & ~M32) | v
        elif c == 0xB82:
            self.minstret = (self.minstret & M32) | (v << 32)

    def trap(self, cause, tval=0):
        rec = dict(pc=self.pc, trap=1, cause=cause, rd=0, wdata=0)
        self.mepc, self.mcause, self.mtval = self.pc, cause, tval & M32
        self.mpie, self.mie_b = self.mie_b, 0
        self.pc = self.mtvec
        return rec

    def step(self, irq=0):
        """one retired instruction or trap -> record dict(pc, insn, rd, wdata, trap, cause)"""
        if irq and self.mie_b and self.meie:
            return self.trap(0x8000000B)
        pc = self.pc
        if pc & 3:
            return self.trap(0, pc)
        if self.err(pc):
            return self.trap(1, pc)
        ir = self.rd(pc, 4)
        x = self.x
        opc, rd, f3, rs1, rs2, f7 = ir & 127, ir >> 7 & 31, ir >> 12 & 7, ir >> 15 & 31, ir >> 20 & 31, ir >> 25
        a, b = x[rs1], x[rs2]
        ii, is_ = sx(ir >> 20, 12), sx((ir >> 25 << 5) | (ir >> 7 & 31), 12)
        ib = sx(((ir >> 31) << 12) | ((ir >> 7 & 1) << 11) | ((ir >> 25 & 63) << 5) | ((ir >> 8 & 15) << 1), 13)
        iu = ir & 0xFFFFF000
        ij = sx(((ir >> 31) << 20) | ((ir >> 12 & 255) << 12) | ((ir >> 20 & 1) << 11) | ((ir >> 21 & 1023) << 1), 21)
        npc, wb = (pc + 4) & M32, None

        def ill():
            r = self.trap(2, ir)
            r["insn"] = ir
            return r

        def alu(fn, alt, p, q):
            if fn == 0:
                return (p - q if alt else p + q) & M32
            if fn == 1:
                return (p << (q & 31)) & M32
            if fn == 2:
                return int(sx(p, 32) < sx(q, 32))
            if fn == 3:
                return int(p < q)
            if fn == 4:
                return p ^ q
            if fn == 5:
                return (sx(p, 32) >> (q & 31)) & M32 if alt else p >> (q & 31)
            if fn == 6:
                return p | q
            return p & q

        if opc == 0x37:
            wb = iu
        elif opc == 0x17:
            wb = (pc + iu) & M32
        elif opc == 0x6F:
            t = (pc + ij) & M32
            if t & 2:
                return dict(self.trap(0, t), insn=ir)
            wb, npc = (pc + 4) & M32, t
        elif opc == 0x67:
            if f3:
                return ill()
            t = (a + ii) & M32 & ~1
            if t & 2:
                return dict(self.trap(0, t), insn=ir)
            wb, npc = (pc + 4) & M32, t
        elif opc == 0x63:
            if f3 in (2, 3):
                return ill()
            sa, sb = sx(a, 32), sx(b, 32)
            take = {0: a == b, 1: a != b, 4: sa < sb, 5: sa >= sb, 6: a < b, 7: a >= b}[f3]
            if take:
                t = (pc + ib) & M32
                if t & 2:
                    return dict(self.trap(0, t), insn=ir)
                npc = t
        elif opc == 0x03:
            if f3 in (3, 6, 7):
                return ill()
            ea = (a + ii) & M32
            n = 1 << (f3 & 3)
            if ea & (n - 1):
                return dict(self.trap(4, ea), insn=ir)
            if self.err(ea):
                return dict(self.trap(5, ea), insn=ir)
            v = self.rd(ea, n)
            wb = v if f3 >= 4 or n == 4 else sx(v, 8 * n) & M32
        elif opc == 0x23:
            if f3 > 2:
                return ill()
            ea = (a + is_) & M32
            n = 1 << f3
            if ea & (n - 1):
                return dict(self.trap(6, ea), insn=ir)
            if self.err(ea):
                return dict(self.trap(7, ea), insn=ir)
            self.wr(ea, n, b)
        elif opc == 0x13:
            if (f3 == 1 and f7) or (f3 == 5 and f7 not in (0, 0x20)):
                return ill()
            wb = alu(f3, f3 == 5 and f7 >> 5 & 1, a, ii & M32)
        elif opc == 0x33:
            if not (f7 == 0 or (f7 == 0x20 and f3 in (0, 5))):
                return ill()
            wb = alu(f3, f7 >> 5 & 1, a, b)
        elif opc == 0x0F:
            pass
        elif opc == 0x73:
            if f3 == 0:
                if ir == 0x73:
                    return dict(self.trap(11), insn=ir)
                if ir == 0x100073:
                    return dict(self.trap(3, pc), insn=ir)
                if ir == 0x30200073:
                    npc = self.mepc
                    self.mie_b, self.mpie = self.mpie, 1
                elif ir != 0x10500073:
                    return ill()
            else:
                c = ir >> 20
                cur = self.csr_read(c, irq)
                wr_ = (f3 & 3) == 1 or rs1 != 0
                if f3 == 4 or cur is None or (c >> 10 == 3 and wr_):
                    return ill()
                src = rs1 if f3 & 4 else a
                new = {1: src, 2: cur | src, 3: cur & ~src & M32}[f3 & 3]
                if wr_:
                    self.csr_write(c, new)
                wb = cur
                if wr_ and c in (0xB02, 0xB82):
                    self.minstret -= 1          # an explicit write replaces this instruction's increment
        else:
            return ill()
        if wb is not None and rd:
            x[rd] = wb & M32
        self.minstret += 1
        self.pc = npc
        return dict(pc=pc, insn=ir, trap=0, cause=0, rd=rd if wb is not None else 0,
                    wdata=(wb & M32) if (wb is not None and rd) else 0)
