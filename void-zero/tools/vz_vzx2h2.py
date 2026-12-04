#!/usr/bin/env python3
"""VZX (compiler output, tools/voidc) -> VZX-H v2 (rtl/vz_engine2.sv) translator, single-token decode (T = 1).

This closes the integration path   VOID LANG -> voidc -> IR -> VZX -> VZX-H v2 -> engine (HDL) -> output:
the engine program is generated from the instructions the compiler emitted, not written by hand.

Supported VZX instructions (anything else raises Unsupported with the instruction index; nothing is skipped):
  NORM  kind 0 (RMS) with an F32 weight          -> NORM (weight vector in the data memory)
  NORM  kind 1 (LayerNorm without affine, OLMo)   -> 8 SIMD commands: SUM, SCALE 1/n (mean), SUBS (x - mean), SUMSQ,
                                                     SCALE 1/n, ADDS eps, RSQRT, SCALE (single-precision accumulation;
                                                     the C runtime accumulates in double: rounding-level difference)
  CLIP  (OLMo clip_qkv)                           -> VPU op 20 CLIP (VZX-H v2 extension, docs/VZXH_COMPAT_CLIP.md)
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
  EMB   (Q4 / F32 table)                          -> indexed DMAD (word 0 bit 1): the row of the token held in the
                                                     input register is gathered from an F32 copy of the table in the
                                                     external image (the copy is made by the C runtime's own EMB, so the
                                                     rows are bit-identical to the CPU path; see c_runtime_embedding)
  BIAS                                            -> VPU / VPUD ADD with the bias vector
  QMV   Q8G64 weight (e.g. a Q8 LM head)          -> the same QMV unit, exactly re-expressed as Q4: a Q8 code
                                                     u = lo + 16 hi splits each 64-group into two Q4 groups (lo with
                                                     scale s and min m, hi with scale 16 s (exact in f16) and min 0);
                                                     the input is duplicated group by group (x'[128g + i] =
                                                     x'[128g + 64 + i] = x[64g + i], VPU copies) so the activation
                                                     quantisation of both halves equals that of the original group.
                                                     Integer dot lo + 16 hi = the Q8 dot; only the float epilogue
                                                     order differs from the CPU kernel (rounding level).
Not supported (reported): PF, LayerNorm with weights, other weight types, T > 1 (prefill runs as T = 1 per position).

Memory: words 0 .. 64 K hold registers, constants, RoPE tables, descriptors (16-bit fields of the v1 opcodes NORM /
VPU / ROUTE / COMB) and as many F32 vectors as fit (a reserve is kept for descriptors); above 64 K: KV caches, F32
matrices, large registers (e.g. the logits) and the F32 vectors that did not fit low. An element-wise op or NORM
whose operands are all below 64 K is emitted as the v1 opcode (as before); otherwise as VPUD descriptors (NORM: the
same six SIMD commands the NORM sequencer issues, tools/vz_vpu.py rmsnorm_cmds, so the result is identical).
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


def c_runtime_embedding(vzm_path, name, chunk=4096):
    """F32 copy of the embedding table `name`, produced by the C runtime executing a compiled VOID LANG program whose
    only instruction is EMB (the same instruction and dequantisation code the CPU path uses for the token embedding),
    so a row gathered by the engine is bit-identical to the CPU's EMB output. Host-side weight preparation (MEASURED-CPU
    tool), not part of the per-token work. Returns bytes [rows, cols] float32."""
    import tempfile
    import shutil
    import vz_import as I
    import vz_lib
    from voidc.voidc import compile_source
    _, ents = I.read_vzm(vzm_path)
    rows, cols = {e["name"]: e for e in ents}[name]["shape"]
    src = (f'model "{vzm_path}";\nconst d = model.d_model;\nconst V = model.vocab;\n'
           f'weight emb_t : tensor<auto, [{rows}, {cols}]> from "{name}";\n'
           f'entry emb(tokens: tensor<i32, [T]>) -> tensor<f32, [T, {cols}]> exact {{\n'
           f'    return embed(emb_t, tokens);\n}}\n')
    tmp = tempfile.mkdtemp(prefix="vzemb_")
    try:
        path = os.path.join(tmp, "emb.vzx")
        compile_source(src, path, entry="emb", model_override=vzm_path)
        m = vz_lib.Model(vzm_path)
        rt = vz_lib.Runtime(path, m, max_t=chunk, max_seq=chunk)
        out = np.empty((rows, cols), np.float32)
        for r0 in range(0, rows, chunk):
            ids = np.arange(r0, min(rows, r0 + chunk), dtype=np.int32)
            out[r0:r0 + len(ids)] = rt.run(tokens=ids, T=len(ids), out_all=True).reshape(len(ids), cols)
        rt.close()
        m.close()
    finally:
        shutil.rmtree(tmp, True)
    return out.tobytes()


class Translator:
    def __init__(self, vzx_path, vzm_path, ext_path, AW=18, max_pos=16, IAW=9, QACT_AW=5, emb_rows=None,
                 low_reserve=24576, ext_align=4096, dext_path=None, q8_layout="group"):
        """emb_rows(weight name) -> F32 table bytes [rows, cols] (needed only for EMB); IAW / QACT_AW: engine2
        parameters the program must fit (program 2**IAW instructions, QMV K <= 64 * 2**QACT_AW). ext_align: alignment of
        each region of the external image (>= 32, the QMV unit's rule; 4096 = the original layout). dext_path: give
        the DMA port its own image (the F32 tables only DMAD reads: embedding, F32 matrices); otherwise both AXI ports
        read the one image at ext_path. Each image must fit the 32-bit AXI address space of its port.
        q8_layout: how a Q8G64 matrix is re-expressed as an exact Q4 [M, 2K] matrix.
          "group"  (default, the original layout): per 64-group the lo group then the hi group; the input is duplicated
                   group by group (2 * K / 64 VPU copies per QMV);
          "split"  : two separate Q4 [M, K] matrices, lo nibbles (scale s, min m) and hi nibbles (scale 16 s, min 0),
                   run as two QMVDs on the SAME input x (the second re-uses the quantised activation: reuse = 1) and one
                   VPU ADD (y = y_lo + y_hi). No input copies, and K / 64 groups instead of 2 K / 64, so a Q8 matrix
                   with K = 8,192 fits QACT_AW 7 (the QMV tile's group count is 8 bits: <= 255 groups). Same integer
                   dots; the float sums differ from the CPU kernel at rounding level only. Used for OLMo-1B (16 Q8
                   matrices with K = 8,192)."""
        if q8_layout not in ("group", "split"):
            raise Unsupported(f"q8_layout {q8_layout}")
        self.q8_layout = q8_layout
        from voidc import vzx
        import vz_import as I
        self.I = I
        self.p = vzx.read(vzx_path)
        self.vzm = vzm_path
        _, ents = I.read_vzm(vzm_path)
        self.by = {e["name"]: e for e in ents}
        self.AW, self.N, self.max_pos = AW, 1 << AW, max_pos
        self.IAW, self.QACT_AW, self.emb_rows, self.low_reserve = IAW, QACT_AW, emb_rows, low_reserve
        self.emb = {}                                  # weight index -> (ext offset, rows, cols)
        self.q8dup = {}                                # Q8 weight name -> duplicated-input buffer (2K words)
        self.mem = {}                                  # address -> list of words (static contents)
        self.lo, self.hi = 16, LOW                     # bump allocators below / above 64 K
        if ext_align < 32 or ext_align & 31:
            raise Unsupported("ext_align must be a multiple of 32")
        self.img = A.ExtImage(ext_align)
        self.dimg = A.ExtImage(ext_align) if dext_path else self.img     # image of the DMA (DMAD) port
        self.qw = {}                                   # weight name -> (codes off, meta off, M, K)
        self.expw = {}                                 # (set idx, suffix) -> (c0, m0, cstride, mstride, M, K)
        self.f32mat = {}                               # weight index -> (local address, rows, cols, ext offset)
        self.kv = {}                                   # layer -> (K cache, V cache, cols)
        self.rope = {}                                 # (heads, hd, theta) -> (CT, ST, NST)
        self.unsupported = []
        p = self.p
        self.ONE, self.ZERO = self._const(1.0), self._const(0.0)
        self.NSCR = self._alloc(8)
        # compact layout (only when the original one cannot fit the 16-bit window): the registers that the v1-only
        # opcodes ROUTE / COMB address (and the expert result slots) stay low, the others go above 64 K when the
        # low window fills; the attention scratch (32-bit ATTD field) goes high. Otherwise the layout is unchanged.
        small = sum(r["cols"] for r in p["regs"] if r["cols"] <= 16384)
        dsp = [i for i in p["insts"] if i["op"] == "DSP"]
        yn = p["topk"] * p["regs"][dsp[0]["o"][0]]["cols"] if dsp else 0
        att = any(i["op"] == "ATT" for i in p["insts"])
        self.compact = self.lo + small + yn + (2 * 4096 + 64 if att else 0) > LOW - low_reserve
        must_low = set()
        for i in p["insts"]:
            if i["op"] == "ROUTE":
                must_low |= {i["o"][0], i["o"][1], i["o"][2]}
            elif i["op"] == "DSP":
                must_low |= {i["o"][0], i["o"][2], i["o"][3]}
        if self.compact:
            self.reg = [None] * len(p["regs"])
            for ri in sorted(must_low):
                self.reg[ri] = self._alloc(p["regs"][ri]["cols"])
            if yn:
                self.yslots = self._alloc(yn)
            for ri, r in enumerate(p["regs"]):
                if self.reg[ri] is None:
                    self.reg[ri] = self._alloc(r["cols"], high=r["cols"] > 16384 or
                                               self.lo + r["cols"] > LOW - low_reserve)
        else:
            self.reg = [self._alloc(r["cols"], high=r["cols"] > 16384) for r in p["regs"]]
        for r in p["regs"]:
            if r["dtype"] not in (0, 1):
                raise Unsupported(f"register dtype {r['dtype']}")
        self.insts = p["insts"]
        self._prepare()
        self.ext_path, self.dext_path = ext_path, dext_path
        for im in {id(self.img): self.img, id(self.dimg): self.dimg}.values():
            if im.size > 1 << 32:
                raise Unsupported(f"external image of {im.size} bytes exceeds the 32-bit AXI address space "
                                  "(give the DMA port its own image: dext_path)")
        self.img.write(ext_path)
        self.ext_bytes = self.img.size
        self.img.parts = None                          # the image lives in the file (can be GBs): free it
        if dext_path:
            self.dimg.write(dext_path)
            self.dext_bytes = self.dimg.size
            self.dimg.parts = None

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
        a = self._alloc(len(v), high=self.lo + len(v) > LOW - self.low_reserve)
        self.mem[a] = v.tolist()
        return a

    def _q8_as_q4(self, b, M, K):
        """Q8G64 blob -> device Q4 image of the [M, 2K] pair matrix (see the module docstring)"""
        G = K // 64
        nw = M * K
        off = nw + (-nw) % 64
        s16 = np.frombuffer(b, "<u2", M * G, off).reshape(M, G)
        off2 = off + M * G * 2 + (-(M * G * 2)) % 64
        m16 = np.frombuffer(b, "<u2", M * G, off2).reshape(M, G)
        u = np.frombuffer(b, np.uint8, nw).reshape(M, G, 64)
        lo, hi = u & 15, u >> 4
        pack = lambda q: (q[:, :, :32] | (q[:, :, 32:] << 4)).astype(np.uint8)          # noqa: E731
        if self.q8_layout == "split":
            codes = (pack(lo).tobytes(), pack(hi).tobytes())
        else:
            codes = np.stack([pack(lo), pack(hi)], axis=2).reshape(M, 2 * G, 32)
        sh = s16.view(np.float16)
        with np.errstate(over="ignore"):
            s2 = (sh.astype(np.float32) * 16).astype(np.float16)
        if not np.array_equal(s2.astype(np.float32), sh.astype(np.float32) * 16):
            raise Unsupported("Q8 scale * 16 not exact in f16")
        mlo = (s16.astype(np.uint32) | (m16.astype(np.uint32) << 16)).astype("<u4")
        mhi = s2.view(np.uint16).astype("<u4")
        if self.q8_layout == "split":
            return codes, (mlo.tobytes(), mhi.tobytes())
        meta = np.stack([mlo, mhi], axis=2).reshape(M, 2 * G)
        return codes.tobytes(), meta.astype("<u4").tobytes()

    def _q4(self, name):
        if name not in self.qw:
            e, b = self._raw(name)
            if e["dtype"] == self.I.DT_Q8:
                M, K = e["shape"]
                if self.q8_layout == "split":
                    if K // 64 > (1 << self.QACT_AW):
                        raise Unsupported(f"{name}: K = {K} > 64 * 2**QACT_AW (raise QACT_AW)")
                    (clo, chi), (mlo, mhi) = self._q8_as_q4(b, M, K)
                    self.qw[name] = (self.img.add(clo), self.img.add(mlo), M, K)
                    self.q8hi = getattr(self, "q8hi", {})
                    self.q8tmp = getattr(self, "q8tmp", {})
                    if M not in self.q8tmp:                # y_hi scratch, one per M (used right after its QMVD)
                        self.q8tmp[M] = self._alloc(M, high=self.lo + M > LOW - self.low_reserve)
                    self.q8hi[name] = (self.img.add(chi), self.img.add(mhi), self.q8tmp[M])
                    return self.qw[name]
                if 2 * K // 64 > (1 << self.QACT_AW):
                    raise Unsupported(f"{name}: Q8 as Q4 pairs needs 2K / 64 <= 2**QACT_AW")
                c, m = self._q8_as_q4(b, M, K)
                self.qw[name] = (self.img.add(c), self.img.add(m), M, 2 * K)
                # one duplication buffer per K, shared by every Q8 matrix of that K (each QMV re-duplicates its own
                # input right before it, so sharing is safe); a model with one Q8 matrix gets the same layout as before
                self.q8buf = getattr(self, "q8buf", {})
                if K not in self.q8buf:
                    self.q8buf[K] = self._alloc(2 * K, high=self.lo + 2 * K > LOW - self.low_reserve)
                self.q8dup[name] = self.q8buf[K]
                return self.qw[name]
            if e["dtype"] != self.I.DT_Q4:
                raise Unsupported(f"{name}: dtype {e['dtype']} (only Q4G64 matrices run on the QMV unit)")
            M, K = e["shape"]
            if K // 64 > (1 << self.QACT_AW):
                raise Unsupported(f"{name}: K = {K} > 64 * 2**QACT_AW (raise QACT_AW)")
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
            off = self.dimg.add(b)
            self.f32mat[idx] = (self._alloc(rows * cols, high=True), rows, cols, off)
        return self.f32mat[idx]

    def _prepare(self):
        """allocate every static resource the program needs (so per-position programs only emit instructions)"""
        p = self.p
        self.nw, self.eps, self.bias = {}, {}, {}
        emb_pending = []
        for k, ins in enumerate(self.insts):
            op, o, im = ins["op"], ins["o"], ins["imm"]
            if op == "EMB":
                if self.emb_rows is None:
                    self.unsupported.append((k, "EMB without an embedding table source (emb_rows)"))
                    continue
                if p["regs"][o[1]]["dtype"] != 1:
                    self.unsupported.append((k, "EMB ids must be i32"))
                    continue
                emb_pending.append(im[0])
            elif op == "BIAS":
                if im[0] not in self.bias:
                    self.bias[im[0]] = self._f32vec(im[0])
            elif op == "NORM":
                if not ((im[1] == 0 and im[0] != 0xFFFFFFFF) or (im[1] == 1 and im[0] == 0xFFFFFFFF)):
                    self.unsupported.append((k, "NORM kind / weight combination"))
                    continue
                if im[1] == 0 and im[0] not in self.nw:
                    self.nw[im[0]] = self._f32vec(im[0])
                n = p["regs"][o[1]]["cols"]
                key = (_eps(im), n)
                if key not in self.eps:
                    self.eps[key] = (self._const(np.float32(key[0])), self._const(1.0 / n))
            elif op == "CLIP":
                self.clipc = getattr(self, "clipc", {})
                if im[0] not in self.clipc:
                    a = self._alloc(1)
                    self.mem[a] = [int(im[0]) & 0xFFFFFFFF]  # the bound's f32 bits, exactly as in the VZX
                    self.clipc[im[0]] = a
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
                self.ascr = getattr(self, "ascr", None) or self._alloc(2 * 4096 + 64, high=self.compact)
            elif op == "ROUTE":
                E = p["regs"][o[2]]["cols"]
                self.rscr = self._alloc(2 * E + 2)
            elif op == "DSP":
                k = p["topk"]
                n = p["regs"][o[0]]["cols"]
                if not hasattr(self, "yslots"):              # one set of slots, re-used by every layer
                    self.yslots = self._alloc(k * n)
            elif op in ("MAP", "END"):
                if op == "MAP" and im[0] not in (0, 1, 2, 3, 4):
                    self.unsupported.append((k, f"MAP fn {im[0]}"))
            else:
                self.unsupported.append((k, op))
        if self.unsupported:
            raise Unsupported(f"unsupported VZX instructions: {self.unsupported}")
        for idx in emb_pending:                         # last in the image: a token id beyond the table -> DECERR
            if idx not in self.emb:
                name = p["weights"][idx]["name"]
                rows, cols = self.by[name]["shape"]
                tb = self.emb_rows(name)
                if len(tb) != rows * cols * 4:
                    raise Unsupported(f"{name}: embedding table size")
                self.emb[idx] = (self.dimg.add(tb), rows, cols)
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

        def low(*spans):
            return all(a + n <= LOW for a, n in spans)

        def vpu(op, n, a, b, d, s, nb=None):
            """element-wise op: v1 VPU if every operand is in the 16-bit window, else a VPUD descriptor"""
            nb = n if nb is None else nb
            if low((a, n), (b, nb), (d, n), (s, 1)):
                P.append(A.h2_ins("VPU", sub=op, ln=n, a=a, b=b, d=d, s=s))
            else:
                P.append(A.h2_ins("VPUD", a=desc([op, n, a, b, d, s, 0, 0])))

        def normv(n, x, w, y, eps, inv, scr):
            if low((x, n), (w, n), (y, n), (eps, 1), (inv, 1), (scr, 1)):
                P.append(A.h2_ins("NORM", ln=n, a=x, b=w, d=y, s=eps, x0=inv, x1=scr))
            else:
                for c in V.rmsnorm_cmds(x, w, y, n, eps, inv, scr):
                    P.append(A.h2_ins("VPUD", a=desc(list(c) + [0, 0])))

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
            if op == "NORM" and im[1] == 1:               # LayerNorm without affine parameters
                n = cols(1)
                e, inv = self.eps[(_eps(im), n)]
                x, y, mu, vr = r(1), r(0), self.NSCR + 2, self.NSCR + 3
                vpu(VOP["SUM"], n, x, 0, mu, 0, nb=0)
                vpu(VOP["SCALE"], 1, mu, 0, mu, inv, nb=0)
                vpu(VOP["SUBS"], n, x, 0, y, mu, nb=0)
                vpu(VOP["SUMSQ"], n, y, 0, vr, 0, nb=0)
                vpu(VOP["SCALE"], 1, vr, 0, vr, inv, nb=0)
                vpu(VOP["ADDS"], 1, vr, 0, vr, e, nb=0)
                vpu(VOP["RSQRT"], 1, vr, 0, vr, 0, nb=0)
                vpu(VOP["SCALE"], n, y, 0, y, vr, nb=0)
                wrote(y)
            elif op == "NORM":
                n = cols(1)
                e, inv = self.eps[(_eps(im), n)]
                normv(n, r(1), self.nw[im[0]], r(0), e, inv, self.NSCR)
                wrote(r(0))
            elif op == "CLIP":
                n = cols(0)
                vpu(VOP["CLIP"], n, r(0), 0, r(0), self.clipc[im[0]], nb=0)
                wrote(r(0))
            elif op == "EMB":
                off, rows, K = self.emb[im[0]]
                P.append(A.h2_ins("DMAD", a=desc([2, off, r(0), K, r(1), K * 4])))
                wrote(r(0))
            elif op == "BIAS":
                n = cols(0)
                vpu(VOP["ADD"], n, r(0), self.bias[im[0]], r(0), 0)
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
                            # a DMAD's local range must not cross a 64 K-word boundary (16-bit local field)
                            n = min(32768, rows * cols_ - done, 0x10000 - ((a + done) & 0xFFFF))
                            P.append(A.h2_ins("DMAD", a=desc([0, off + done * 4, a + done, n])))
                            done += n
                    P.append(A.h2_ins("VPUD", a=desc([S.OP_MV, cols_, r(1), a, r(0), self.ONE, rows, cols_])))
                    wrote(r(0))
                else:
                    wn = p["weights"][im[0]]["name"]
                    c, m, M, K = self.qw[wn]
                    if wn in getattr(self, "q8hi", {}):      # Q8, "split": lo and hi Q4 matrices on the same x
                        ch, mh, tmp = self.q8hi[wn]
                        qmvd(c, m, M, K, r(1), r(0))
                        qmvd(ch, mh, M, K, r(1), tmp)            # reuse = 1: x is still quantised in the tile
                        vpu(VOP["ADD"], M, r(0), tmp, r(0), 0)
                        wrote(r(0))
                    elif wn in self.q8dup:                  # Q8 as Q4 pairs: duplicate the input per 64-group
                        xd = self.q8dup[wn]
                        for g in range(K // 128):
                            for h in (0, 64):
                                vpu(VOP["SCALE"], 64, r(1) + 64 * g, 0, xd + 128 * g + h, self.ONE, nb=0)
                        state["qx"] = None
                        qmvd(c, m, M, K, xd, r(0))
                    else:
                        qmvd(c, m, M, K, r(1), r(0))
            elif op == "MAP":
                n = cols(0)
                fn = im[0]
                if fn == 2:
                    vpu(VOP["SCALE"], n, r(1), 0, r(0), self.ONE, nb=0)
                else:
                    name = {0: "ADD", 1: "SILU_MUL", 3: "MUL", 4: "SILU"}[fn]
                    two = o[2] != 0xFFFF
                    vpu(VOP[name], n, r(1), r(2) if two else 0, r(0), 0, nb=n if two else 0)
                wrote(r(0))
            elif op == "ROPE":
                heads, hd = im[0], im[1]
                CT, ST, NST = self.rope[(heads, hd, _eps(im))]
                x = r(0)
                n = heads * hd
                T1, T2 = self.t1, self.t2
                vpu(VOP["MUL"], n, x, CT, T1, 0)
                for h in range(heads):
                    b = x + h * hd
                    vpu(VOP["MUL"], hd // 2, b + hd // 2, NST, T2 + h * hd, 0)
                    vpu(VOP["MUL"], hd // 2, b, ST, T2 + h * hd + hd // 2, 0)
                vpu(VOP["ADD"], n, T1, T2, x, 0)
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
        if len(P) > (1 << self.IAW):
            raise Unsupported(f"program of {len(P)} instructions (engine2 IAW {self.IAW}: {1 << self.IAW})")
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
        hi_t = self.compact and self.lo + 2 * n > LOW - 16384      # keep 16 K low words for descriptors
        self.t1, self.t2 = self._alloc(n, high=hi_t), self._alloc(n, high=hi_t)
        self.desc_base = self._alloc(0)
        mem = np.zeros(self.N, np.uint32)
        for a, w in self.mem.items():
            mem[a:a + len(w)] = w
        return mem
