"""VOID ISA v0: binary program format (.vzx) — builder (assembler), reader and disassembler.

Mirrors src/vz_rt.h exactly (struct layouts are packed little-endian). The C runtime is the executor."""
import struct

MAGIC, VERSION = 0x3058585A, 0
F32, I32 = 0, 1
ROWS_FIXED, ROWS_T, ROWS_TK, ROWS_N, ROWS_OUT = 0, 1, 2, 3, 4
HOST, BANK = 0, 1
OPS = ["END", "EMB", "NORM", "QMV", "MAP", "CLIP", "ROPE", "KVW", "ATT", "ROUTE", "DSP", "BIAS", "PF",
       "LATT", "MLA", "SATT", "SROUTE"]
V1_OPS = {"PF"}                      # opcodes that need VZX version 1
V2_OPS = {"LATT", "MLA", "SATT", "SROUTE"}   # S4: opcodes that need VZX version 2
OP = {n: i for i, n in enumerate(OPS)}
MAP_FN = {"add": 0, "silu_mul": 1, "copy": 2, "mul": 3, "silu": 4}
NORM_KIND = {"rms": 0, "layer_noaffine": 1}
FLAG_LAST = 1
W_EXPERT = 0x8000
NONE = 0xFFFF
ROWS_NAMES = ["fixed", "T", "T*k", "N", "out"]

HDR = struct.Struct("<" + "I" * 9 + "7I")
REG = struct.Struct("<BBBBIII")
WGT = struct.Struct("<III4Ii")
INS = struct.Struct("<BBH6H4I")


class Program:
    def __init__(self, topk=1):
        self.strs, self.str_off = bytearray(), {}
        self.regs, self.weights, self.insts = [], [], []
        self.in_reg = self.out_reg = 0
        self.topk = topk
        self.version = None               # None: lowest version that holds every opcode used

    def s(self, text):
        if text not in self.str_off:
            self.str_off[text] = len(self.strs)
            self.strs += text.encode() + b"\0"
        return self.str_off[text]

    def reg(self, name, cols, rows=ROWS_T, dtype=F32, rows_fixed=0, place=HOST):
        self.regs.append((dtype, rows, place, rows_fixed, cols, self.s(name), name))
        return len(self.regs) - 1

    def weight(self, name):
        for i, w in enumerate(self.weights):
            if w[0] == 0 and w[1] == name:
                return i
        self.weights.append((0, name, (), -1))
        return len(self.weights) - 1

    def expert_set(self, prefix_fmt, suffixes, layer):
        self.weights.append((1, prefix_fmt, tuple(suffixes), layer))
        return len(self.weights) - 1

    @staticmethod
    def expert_w(set_idx, suffix_idx):
        return W_EXPERT | (set_idx << 4) | suffix_idx

    def ins(self, op, ops=(), imm=(), flags=0):
        o = list(ops) + [NONE] * (6 - len(ops))
        im = []
        for v in imm:
            if isinstance(v, float):
                im.append(struct.unpack("<I", struct.pack("<f", v))[0])
            else:
                im.append(int(v) & 0xFFFFFFFF)
        im += [0] * (4 - len(im))
        self.insts.append((OP[op] if isinstance(op, str) else op, flags, o, im))
        return len(self.insts) - 1

    @staticmethod
    def dbl(x):
        """a double as two 32-bit immediates"""
        lo, hi = struct.unpack("<II", struct.pack("<d", x))
        return [lo, hi]

    def to_bytes(self):
        used = {OPS[i[0]] for i in self.insts}
        ver = self.version if self.version is not None else (2 if used & V2_OPS else 1 if used & V1_OPS else VERSION)
        b = bytearray(HDR.pack(MAGIC, ver, len(self.regs), len(self.weights), len(self.insts), len(self.strs),
                               self.in_reg, self.out_reg, self.topk, *([0] * 7)))
        b += self.strs
        for dt, rows, place, rf, cols, nm, _ in self.regs:
            b += REG.pack(dt, rows, place, 0, rf, cols, nm)
        for kind, name, suff, layer in self.weights:
            so = [self.s(x) for x in suff] + [0] * (4 - len(suff))
            b += WGT.pack(kind, self.s(name), len(suff), *so, layer)
        # strings may have grown while packing weights: rebuild once with the final table
        if len(b) != HDR.size + len(self.strs) + REG.size * len(self.regs) + WGT.size * len(self.weights):
            return self.to_bytes()
        for op, flags, o, im in self.insts:
            b += INS.pack(op, flags, 0, *o, *im)
        return bytes(b)

    def save(self, path):
        with open(path, "wb") as f:
            f.write(self.to_bytes())
        return path


def read(path):
    with open(path, "rb") as f:
        data = f.read()
    h = HDR.unpack_from(data, 0)
    assert h[0] == MAGIC, "not a VZX file"
    nr, nw, ni, ns = h[2:6]
    off = HDR.size
    strs = data[off:off + ns]
    off += ns
    s = lambda o: strs[o:strs.index(b"\0", o)].decode()
    regs = []
    for _ in range(nr):
        dt, rows, place, _p, rf, cols, nm = REG.unpack_from(data, off)
        regs.append(dict(dtype=dt, rows=rows, place=place, rows_fixed=rf, cols=cols, name=s(nm)))
        off += REG.size
    ws = []
    for _ in range(nw):
        kind, nm, ns_, s0, s1, s2, s3, layer = WGT.unpack_from(data, off)
        ws.append(dict(kind=kind, name=s(nm), suffix=[s(x) for x in (s0, s1, s2, s3)[:ns_]], layer=layer))
        off += WGT.size
    ins = []
    for _ in range(ni):
        op, fl, _p, *rest = INS.unpack_from(data, off)
        ins.append(dict(op=OPS[op], flags=fl, o=rest[:6], imm=rest[6:]))
        off += INS.size
    return dict(version=h[1], in_reg=h[6], out_reg=h[7], topk=h[8], regs=regs, weights=ws, insts=ins, bytes=len(data))


def disasm(path):
    p = read(path)
    out = [f"; VZX v{p['version']}  regs={len(p['regs'])} weights={len(p['weights'])} insts={len(p['insts'])} bytes={p['bytes']}"
           f" in=r{p['in_reg']} out=r{p['out_reg']} k={p['topk']}"]
    for i, r in enumerate(p["regs"]):
        rows = r["rows_fixed"] if r["rows"] == ROWS_FIXED else ROWS_NAMES[r["rows"]]
        out.append(f".reg r{i} {'f32' if r['dtype'] == F32 else 'i32'}[{rows},{r['cols']}] @{'host' if r['place'] == 0 else 'bank'} ; {r['name']}")
    for i, w in enumerate(p["weights"]):
        out.append(f".weight w{i} " + (w["name"] if w["kind"] == 0 else f"experts {w['name']}{{{','.join(w['suffix'])}}} layer {w['layer']}"))
    for i, x in enumerate(p["insts"]):
        ops = ", ".join(f"r{o}" for o in x["o"] if o != NONE)
        out.append(f"{i:5d}  {x['op']:<6} {ops:<28} imm={[hex(v) for v in x['imm']]}" + (" LAST" if x["flags"] & FLAG_LAST else ""))
    return "\n".join(out)
