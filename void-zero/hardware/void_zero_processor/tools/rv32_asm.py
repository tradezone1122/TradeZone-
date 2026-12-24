#!/usr/bin/env python3
"""Minimal RV32I + Zicsr encoder used by the processor tests (random lock-step programs). Not a general assembler."""
R = {"r": 0x33, "i": 0x13, "ld": 0x03, "st": 0x23, "br": 0x63}
ALU = {"add": (0, 0), "sub": (0, 0x20), "sll": (1, 0), "slt": (2, 0), "sltu": (3, 0), "xor": (4, 0), "srl": (5, 0),
       "sra": (5, 0x20), "or": (6, 0), "and": (7, 0)}
ALUI = {"addi": 0, "slti": 2, "sltiu": 3, "xori": 4, "ori": 6, "andi": 7}
SHI = {"slli": (1, 0), "srli": (5, 0), "srai": (5, 0x20)}
LD = {"lb": 0, "lh": 1, "lw": 2, "lbu": 4, "lhu": 5}
ST = {"sb": 0, "sh": 1, "sw": 2}
BR = {"beq": 0, "bne": 1, "blt": 4, "bge": 5, "bltu": 6, "bgeu": 7}
CSR = {"csrrw": 1, "csrrs": 2, "csrrc": 3, "csrrwi": 5, "csrrsi": 6, "csrrci": 7}


def r(op, rd, rs1, rs2):
    f3, f7 = ALU[op]
    return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | 0x33


def i(op, rd, rs1, imm):
    if op in SHI:
        f3, f7 = SHI[op]
        return (f7 << 25) | ((imm & 31) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | 0x13
    if op in LD:
        return ((imm & 0xFFF) << 20) | (rs1 << 15) | (LD[op] << 12) | (rd << 7) | 0x03
    if op == "jalr":
        return ((imm & 0xFFF) << 20) | (rs1 << 15) | (rd << 7) | 0x67
    return ((imm & 0xFFF) << 20) | (rs1 << 15) | (ALUI[op] << 12) | (rd << 7) | 0x13


def s(op, rs2, rs1, imm):
    imm &= 0xFFF
    return ((imm >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (ST[op] << 12) | ((imm & 31) << 7) | 0x23


def b(op, rs1, rs2, off):
    off &= 0x1FFF
    return (((off >> 12) & 1) << 31) | (((off >> 5) & 63) << 25) | (rs2 << 20) | (rs1 << 15) | (BR[op] << 12) | \
        (((off >> 1) & 15) << 8) | (((off >> 11) & 1) << 7) | 0x63


def u(op, rd, imm20):
    return ((imm20 & 0xFFFFF) << 12) | (rd << 7) | (0x37 if op == "lui" else 0x17)


def jal(rd, off):
    off &= 0x1FFFFF
    return (((off >> 20) & 1) << 31) | (((off >> 1) & 1023) << 21) | (((off >> 11) & 1) << 20) | \
        (((off >> 12) & 255) << 12) | (rd << 7) | 0x6F


def csr(op, rd, src, c):
    return (c << 20) | (src << 15) | (CSR[op] << 12) | (rd << 7) | 0x73


def li(rd, v):
    """lui + addi for any 32-bit constant"""
    v &= 0xFFFFFFFF
    lo = v & 0xFFF
    if lo >= 0x800:
        lo -= 0x1000
    hi = ((v - lo) >> 12) & 0xFFFFF
    return [u("lui", rd, hi), i("addi", rd, rd, lo)]


ECALL, EBREAK, MRET, WFI, FENCE = 0x73, 0x100073, 0x30200073, 0x10500073, 0x0FF0000F
