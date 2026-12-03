#!/usr/bin/env python3
"""VZX (compiler output, tools/voidc) -> VZX-H v2 (rtl/vz_engine2.sv) translator, single-token decode (T = 1).

This closes the integration path   VOID LANG -> voidc -> IR -> VZX -> VZX-H v2 -> engine (HDL) -> output:
the engine program is generated from the instructions the compiler emitted, not written by hand.

Supported VZX instructions (anything else raises Unsupported with the instruction index; nothing is skipped):
  NORM  kind 0 (RMS) with an F32 weight          -> NORM (weight vector in the data memory)
  QMV   Q4G64 weight                              -> QMVD (weights in the external image; activation re-use when the
                                                     previous QMVD quantised the same, unmodified input)
        F32 weight [N, K] (e.g. the MoE router)  -> DMAD of the matrix into the data memory (first position only) +
                                                     VPUD MV
        expert-relative Q4 weight (in DSP region) -> QMVD with the expert index read from the ROUTE ids (descriptor
                                                     word 6) and the expert stride of the external image
  MAP   ADD / SILU_MUL / MUL / SILU / COPY        -> VPU ADD / SILU_MUL / MUL / SILU / SCALE by 1.0
  ROPE  (NeoX half split, theta from the VZX)     -> VPU MUL / ADD with host cos / sin tables of the position
  KVW                                             -> VPUD copies (SCALE by 1.0) into the layer's K / V cache
  ATT   (causal, GQA)                             -> one ATTD per query head over the cache (n = pos + 1)
  ROUTE softmax top-k (norm_topk 0 / 1)           -> ROUTE (mode softmax; renorm iff norm_topk)
  DSP   (region per selected expert, combine)     -> region instructions k times (expert j: ids[j]) + COMB
  END                                             -> END
Not supported (reported): EMB, CLIP, BIAS, PF, LayerNorm, Q8 / other weight types, T > 1 (prefill).

Memory: words 0 .. 64 K hold registers, F32 vectors, constants, RoPE tables, descriptors (16-bit fields of the v1
opcodes NORM / VPU / ROUTE / COMB); above 64 K: KV caches and F32 matrices (32-bit descriptors only).
Labels: the translation is software; running the result is HDL-SIM (cycles, not hardware).
"""
import ctypes
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vz_a5 as A  # noqa: E402
import vz_simd as S  # noqa: E402
import vz_vpu as V  # noqa: E402

LOW = 0x10000                 # first word above the 16-bit window


class Unsupported(Exception):
    pass


def _f(v):
    return int(np.float32(v).view(np.uint32))


def _eps(im):
    return struct.unpack("<d", struct.pack("<II", im[2] & 0xFFFFFFFF, im[3] & 0xFFFFFFFF))[0]


def rope_tables(pos, hd, theta):
    """cos / sin of the position, computed as the C runtime does (float32 angle, libm cosf / sinf)."""
    lm = ctypes.CDLL("libm.so.6")
    lm.cosf.restype = lm.sinf.restype = ctypes.c_float
    lm.cosf.argtypes = lm.sinf.argtypes = [ctypes.c_float]
    half = hd // 2
    c = np.zeros(half, np.float32)
    s = np.zeros(half, np.float32)
    for i in range(half):
        inv = np.float32(1.0 / pow(theta, (2 * i) / hd))
        ang = np.float32(np.float32(pos) * inv)
        c[i], s[i] = lm.cosf(float(ang)), lm.sinf(float(ang))
    return c, s


class Translator:
    def __init__(self, vzx_path, vzm_path, ext_path, AW=18, max_pos=16):
        from voidc import vzx
        import vz_import as I
        self.I = I
        self.p = vzx.read(vzx_path)
        self.vzm = vzm_path
        _, ents = I.read_vzm(vzm_path)
        self.by = {e["name"]: e for e in ents}
        self.AW, self.N, self.max_pos = AW, 1 << AW, max_pos
        self.mem = {}                                  # address -> list of words (static contents)
        self.lo, self.hi = 16, LOW                     # bump allocators below / above 64 K
        self.img = A.ExtImage()
        self.qw = {}                                   # weight name -> (codes off, meta off, M, K)
        self.expw = {}                                 # (set idx, suffix) -> (c0, m0, cstride, mstride, M, K)
        self.f32mat = {}                               # weight index -> (local address, rows, cols, ext offset)
        self.kv = {}                                   # layer -> (K cache, V cache, cols)
        self.rope = {}                                 # (heads, hd, theta) -> (CT, ST, NST)
        self.unsupported = []
        p = self.p
        self.ONE, self.ZERO = self._const(1.0), self._const(0.0)
        self.NSCR = self._alloc(8)
        self.reg = [self._alloc(r["cols"]) for r in p["regs"]]
        for r in p["regs"]:
            if r["dtype"] not in (0, 1):
                raise Unsupported(f"register dtype {r['dtype']}")
        self.insts = p["insts"]
        self._prepare()
        self.ext_path = ext_path
        self.img.write(ext_path)

    # ------------------------------------------------------------------ allocation and static data
    def _alloc(self, n, high=False):
        if high:
            a = self.hi
            self.hi += n
            if self.hi > self.N:
                raise Unsupported("data memory too small (raise AW)")
        else:
            a = self.lo
            self.lo += n
            if self.lo > LOW:
                raise Unsupported("low data memory (16-bit window) too small")
        return a

    def _const(self, v):
        a = self._alloc(1)
        self.mem[a] = [_f(v)]
        return a

    def _raw(self, name):
        e = self.by.get(name)
        if e is None:
            raise Unsupported(f"weight {name} not in the model")
        with open(self.vzm, "rb") as f:
            f.seek(e["offset"])
            return e, f.read(e["nbytes"])

    def _f32vec(self, idx):
        w = self.p["weights"][idx]
        e, b = self._raw(w["name"])
        if e["dtype"] != self.I.DT_F32:
            raise Unsupported(f"{w['name']}: vector weight must be F32")
        v = np.frombuffer(b, np.uint32)
        a = self._alloc(len(v))
        self.mem[a] = v.tolist()
        return a

    def _q4(self, name):
        if name not in self.qw:
            e, b = self._raw(name)
            if e["dtype"] != self.I.DT_Q4:
                raise Unsupported(f"{name}: dtype {e['dtype']} (only Q4G64 matrices run on the QMV unit)")
            M, K = e["shape"]
            c, m, _, _, _ = A.q4_device_image(b, M, K)
            self.qw[name] = (self.img.add(c), self.img.add(m), M, K)
        return self.qw[name]

    def _expert_set(self, set_idx, suffix):
        key = (set_idx, suffix)
        if key not in self.expw:
            w = self.p["weights"][set_idx]
            if w["kind"] != 1:
                raise Unsupported("expert-relative weight outside an expert set")
            sfx = w["suffix"][suffix]
            n = 0
            while (w["name"] % n) + sfx in self.by:
                n += 1
            cs, blobs = [], []
            M = K = None
            for e in range(n):
                ent, b = self._raw((w["name"] % e) + sfx)
                if ent["dtype"] != self.I.DT_Q4:
                    raise Unsupported(f"expert weight dtype {ent['dtype']}")
                M, K = ent["shape"]
                c, m, _, _, _ = A.q4_device_image(b, M, K)
                cs.append(self.img.add(c))
                blobs.append(m)
            ms = [self.img.add(m) for m in blobs]
            if n < 1 or (n > 1 and (len(set(np.diff(cs))) != 1 or len(set(np.diff(ms))) != 1)):
                raise Unsupported("expert matrices not at a constant stride")
            self.expw[key] = (cs[0], ms[0], (cs[1] - cs[0]) if n > 1 else 0, (ms[1] - ms[0]) if n > 1 else 0, M, K)
        return self.expw[key]

    def _f32mat(self, idx):
        if idx not in self.f32mat:
            w = self.p["weights"][idx]
            e, b = self._raw(w["name"])
            rows, cols = e["shape"]
            off = self.img.add(b)
            self.f32mat[idx] = (self._alloc(rows * cols, high=True), rows, cols, off)
        return self.f32mat[idx]

    def _prepare(self):
        """allocate every static resource the program needs (so per-position programs only emit instructions)"""
        p = self.p
        self.nw, self.eps = {}, {}
        for k, ins in enumerate(self.insts):
            op, o, im = ins["op"], ins["o"], ins["imm"]
            if op == "NORM":
                if im[1] != 0 or im[0] == 0xFFFFFFFF:
                    self.unsupported.append((k, "NORM kind / no weight"))
                    continue
                if im[0] not in self.nw:
                    self.nw[im[0]] = self._f32vec(im[0])
                n = p["regs"][o[1]]["cols"]
                key = (_eps(im), n)
                if key not in self.eps:
                    self.eps[key] = (self._const(np.float32(key[0])), self._const(1.0 / n))
            elif op == "QMV":
                if im[0] & 0x8000:
                    self._expert_set((im[0] >> 4) & 0x7FF, im[0] & 0xF)
                else:
                    name = p["weights"][im[0]]["name"]
                    e = self.by.get(name)
                    if e is not None and e["dtype"] == self.I.DT_F32:
                        self._f32mat(im[0])
                    else:
                        self._q4(name)
            elif op == "ROPE":
                theta = _eps(im)
                key = (im[0], im[1], theta)
                if key not in self.rope:
                    hd = im[1]
                    self.rope[key] = (self._alloc(im[0] * hd), self._alloc(hd // 2), self._alloc(hd // 2))
            elif op == "KVW":
                cols = p["regs"][o[1]]["cols"]
                if im[0] not in self.kv:
                    self.kv[im[0]] = (self._alloc(self.max_pos * cols, high=True),
                                      self._alloc(self.max_pos * cols, high=True), cols)
            elif op == "ATT":
                self.sca = getattr(self, "sca", {})
                if im[3] not in self.sca:
                    self.sca[im[3]] = self._const(np.float32(1.0 / np.sqrt(im[3])))
                self.ascr = getattr(self, "ascr", None) or self._alloc(2 * 4096 + 64)
            elif op == "ROUTE":
                E = p["regs"][o[2]]["cols"]
                self.rscr = self._alloc(2 * E + 2)
            elif op == "DSP":
                k = p["topk"]
                n = p["regs"][o[0]]["cols"]
                self.yslots = self._alloc(k * n)
            elif op in ("MAP", "END"):
                if op == "MAP" and im[0] not in (0, 1, 2, 3, 4):
                    self.unsupported.append((k, f"MAP fn {im[0]}"))
            else:
                self.unsupported.append((k, op))
        if self.unsupported:
            raise Unsupported(f"unsupported VZX instructions: {self.unsupported}")
        self.desc_base = self._alloc(0)

    # ------------------------------------------------------------------ per-position program
    def program(self, pos):
        """returns (VZX-H v2 program, {address: words}) for decode position `pos` (KV length pos + 1)."""
        if pos >= self.max_pos:
            raise Unsupported("position beyond the KV cache allocation")
        p, R, VOP = self.p, self.reg, V.VOP
        P, dsc = [], {}
        nxt = [self.desc_base]
        state = dict(qx=None)                           # address of the activation quantised in the QMV tile

        def desc(words):
            a = nxt[0]
            dsc[a] = [int(w) & 0xFFFFFFFF for w in words]
            nxt[0] += 12
            if nxt[0] > LOW:
                raise Unsupported("descriptor area beyond 64 K")
            return a

        def wrote(addr):
            if state["qx"] == addr:
                state["qx"] = None

        def qmvd(codes, meta, M, K, x, y, idx=0xFFFFFFFF, cs=0, ms=0):
            reuse = 1 if state["qx"] == x else 0
            blk = M
            while blk > 16 and ((blk // 16) * (K // 64) > 4096 or blk // 16 > 256):
                blk //= 2
            blk = max(16, blk - blk % 16)
            P.append(A.h2_ins("QMVD", a=desc(A.qmv_desc(codes, meta, M, K, x, y, idx=idx, cstride=cs, mstride=ms,
                                                       reuse=reuse, blk=blk))))
            state["qx"] = x
            wrote(y) if y != x else None

        def emit(ins, regmap, expert_ids=None):
            op, o, im = ins["op"], ins["o"], ins["imm"]
            def r(i):
                # region registers: the input register reads as x until the region writes it (rin may equal rout)
                if regmap and i == 0 and o[0] in regmap.get("out", {}):
                    regmap["written"].add(o[0])
                    return regmap["out"][o[0]]
                if regmap and o[i] in regmap.get("written", ()):
                    return regmap["out"][o[i]]
                if regmap and o[i] in regmap.get("in", {}):
                    return regmap["in"][o[i]]
                return R[o[i]]
            cols = lambda i: p["regs"][o[i]]["cols"]                      # noqa: E731
            if op == "NORM":
                n = cols(1)
                e, inv = self.eps[(_eps(im), n)]
                P.append(A.h2_ins("NORM", ln=n, a=r(1), b=self.nw[im[0]], d=r(0), s=e, x0=inv, x1=self.NSCR))
                wrote(r(0))
            elif op == "QMV":
                if im[0] & 0x8000:
                    c0, m0, cs, ms, M, K = self.expw[((im[0] >> 4) & 0x7FF, im[0] & 0xF)]
                    qmvd(c0, m0, M, K, r(1), r(0), idx=expert_ids, cs=cs, ms=ms)
                elif im[0] in self.f32mat:
                    a, rows, cols_, off = self.f32mat[im[0]]
                    if pos == 0:
                        done = 0
                        while done < rows * cols_:
                            n = min(32768, rows * cols_ - done)
                            P.append(A.h2_ins("DMAD", a=desc([0, off + done * 4, a + done, n])))
                            done += n
                    P.append(A.h2_ins("VPUD", a=desc([S.OP_MV, cols_, r(1), a, r(0), self.ONE, rows, cols_])))
                    wrote(r(0))
                else:
                    c, m, M, K = self.qw[p["weights"][im[0]]["name"]]
                    qmvd(c, m, M, K, r(1), r(0))
            elif op == "MAP":
                n = cols(0)
                fn = im[0]
                if fn == 2:
                    P.append(A.h2_ins("VPU", sub=VOP["SCALE"], ln=n, a=r(1), d=r(0), s=self.ONE))
                else:
                    name = {0: "ADD", 1: "SILU_MUL", 3: "MUL", 4: "SILU"}[fn]
                    P.append(A.h2_ins("VPU", sub=VOP[name], ln=n, a=r(1), b=r(2) if o[2] != 0xFFFF else 0, d=r(0)))
                wrote(r(0))
            elif op == "ROPE":
                heads, hd = im[0], im[1]
                CT, ST, NST = self.rope[(heads, hd, _eps(im))]
                x = r(0)
                n = heads * hd
                T1, T2 = self.t1, self.t2
                P.append(A.h2_ins("VPU", sub=VOP["MUL"], ln=n, a=x, b=CT, d=T1))
                for h in range(heads):
                    b = x + h * hd
                    P.append(A.h2_ins("VPU", sub=VOP["MUL"], ln=hd // 2, a=b + hd // 2, b=NST, d=T2 + h * hd))
                    P.append(A.h2_ins("VPU", sub=VOP["MUL"], ln=hd // 2, a=b, b=ST, d=T2 + h * hd + hd // 2))
                P.append(A.h2_ins("VPU", sub=VOP["ADD"], ln=n, a=T1, b=T2, d=x))
                wrote(x)
            elif op == "KVW":
                KC, VC, kvc = self.kv[im[0]]
                P.append(A.h2_ins("VPUD", a=desc([VOP["SCALE"], kvc, r(1), 0, KC + pos * kvc, self.ONE, 0, 0])))
                P.append(A.h2_ins("VPUD", a=desc([VOP["SCALE"], kvc, r(2), 0, VC + pos * kvc, self.ONE, 0, 0])))
            elif op == "ATT":
                layer, H, KVH, hd = im[0], im[1], im[2], im[3]
                KC, VC, kvc = self.kv[layer]
                g = H // KVH
                for h in range(H):
                    kvh = h // g
                    P.append(A.h2_ins("ATTD", a=desc([r(1) + h * hd, KC + kvh * hd, VC + kvh * hd, pos + 1, hd,
                                                      r(0) + h * hd, self.sca[hd], self.ascr, 1, kvc, 0, 0])))
                wrote(r(0))
            elif op == "ROUTE":
                k, norm = im[0], im[1]
                E = cols(2)
                sub = k | (0 if norm else (1 << 7))
                P.append(A.h2_ins("ROUTE", sub=sub, ln=E, a=r(2), b=0, d=r(1), s=self.ONE, x0=r(0), x1=self.rscr))
                wrote(r(0)), wrote(r(1))
            elif op == "DSP":
                out, x, ids, w, rin, rout = o[:6]
                start, length = im[1], im[2]
                k = p["topk"]
                n = p["regs"][out]["cols"]
                for j in range(k):
                    slot = self.yslots + j * n
                    rm = {"in": {rin: R[x]}, "out": {rout: slot}, "written": set()}
                    for ri in self.insts[start:start + length]:
                        emit(ri, rm, expert_ids=R[ids] + j)
                P.append(A.h2_ins("COMB", sub=k, ln=n, a=self.yslots, b=R[w], d=R[out]))
                wrote(R[out])
            elif op == "END":
                P.append(A.h2_ins("END"))
            else:
                raise Unsupported(op)

        for ins in self.insts:
            emit(ins, {})
            if ins["op"] == "END":
                break
        if len(P) > 512:
            raise Unsupported(f"program of {len(P)} instructions (engine2 IAW 9: 512)")
        return P, dsc

    def position_data(self, pos):
        """host-provided words for this position: RoPE cos / sin tables"""
        d = {}
        for (heads, hd, theta), (CT, ST, NST) in self.rope.items():
            c, s = rope_tables(pos, hd, theta)
            d[CT] = np.tile(np.concatenate([c, c]), heads).view(np.uint32).tolist()
            d[ST] = s.view(np.uint32).tolist()
            d[NST] = (-s).view(np.uint32).tolist()
        return d

    def finalize(self):
        """allocate the RoPE temporaries (largest ROPE) and return the initial data memory"""
        n = max([h * d for (h, d, _) in self.rope] or [0])
        self.t1, self.t2 = self._alloc(n), self._alloc(n)
        self.desc_base = self._alloc(0)
        mem = np.zeros(self.N, np.uint32)
        for a, w in self.mem.items():
            mem[a:a + len(w)] = w
        return mem
