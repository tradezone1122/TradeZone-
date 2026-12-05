#!/usr/bin/env python3
"""VOID ZERO — SPEED-B1: Kimi K3.1 dense BF16 matrices -> VOID Q8G64 / Q4G64 (VZM layouts of tools/vz_import.py, read by
the C kernel vz_matmul and the engine QMV unit). Quantiser in C (src/vz_kimi.c vz_quant_bf16, OpenMP).

Why: the measured whole-model run reads 111.5 GB of dense BF16 weights per token (82 % of 135 GB per token); a packed
copy written once to the external SSD cuts that to 59.2 GB (Q8G64, 8.5 bit) or 31.4 GB (Q4G64, 4.5 bit). The accuracy of
each choice is measured on real Kimi matrices with real captured activations (tools/vz_kimi_pack_study.py) and end to
end against the BF16 reference logits before a format is used.
    Packed(w_bf16_bits, "q8" | "q4")(x)  ->  x @ W^T  (C kernel)
"""
import ctypes as C
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vz_import as I  # noqa: E402
import vz_kimi_real as R  # noqa: E402

LIB = R.LIB
LIB.vz_quant_bf16.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p,
                              C.POINTER(C.c_double)]
LIB.vz_quant_bf16.restype = C.c_int
FMT = {"q8": (I.DT_Q8, 0, 8.5), "q4": (I.DT_Q4, 1, 4.5)}


def quant(w, fmt):
    """w: BF16 bits uint16 [M][K] -> (blob bytes in the VZM layout, rel weight error ||W - Wq|| / ||W||)"""
    w = np.ascontiguousarray(w, np.uint16)
    M, K = w.shape
    dt, q4, _ = FMT[fmt]
    G = K // 64
    codes = np.empty(M * K // 2 if q4 else M * K, np.uint8)
    s16 = np.empty(M * G, np.uint16)
    m16 = np.empty(M * G, np.uint16)
    e = (C.c_double * 2)()
    rc = LIB.vz_quant_bf16(w.ctypes.data, M, K, q4, codes.ctypes.data, s16.ctypes.data, m16.ctypes.data, e)
    if rc:
        raise ValueError(f"vz_quant_bf16 failed for shape {w.shape}")
    blob = I.pad64(codes.tobytes()) + I.pad64(s16.tobytes()) + I.pad64(m16.tobytes())
    return blob, float(np.sqrt(e[0] / e[1])) if e[1] > 0 else 0.0


def outlier_channels(x, k, thresh=8.0):
    """calibration: input channels whose |x| reaches thresh x the row RMS in any calibration row, largest first, <= k"""
    x = np.asarray(x, np.float64)
    r = np.abs(x) / np.sqrt((x * x).mean(1, keepdims=True) + 1e-30)
    m = r.max(0)
    idx = [int(i) for i in np.argsort(-m)[:k] if m[i] >= thresh]
    return sorted(idx)


class Packed:
    """one dense matrix as a VOID Q8G64 / Q4G64 tensor; y = x @ W^T by vz_matmul.
    keep_cols (outlier split): these input channels are kept EXACT (fp32 copy of the BF16 columns, M x k x 4 bytes);
    the packed part is quantised with them zeroed and fed with them zeroed, so neither the 4 / 8-bit weight error nor
    the kernel's int8 activation quantisation sees the massive activations of these channels."""

    def __init__(self, w, fmt, keep_cols=None, _stored=None):
        if _stored is not None:                      # from a PackStore file: no quantisation, blob is an mmap view
            self.fmt, self.M, self.K, self.cols, self.wc, self.blob, self.rel_w = _stored
            self.nbytes = self.blob.nbytes + (0 if self.wc is None else self.M * len(self.cols) * 2 + len(self.cols) * 4)
            self.t = R.VzTensor()
            R.chk(LIB.vz_tensor_from_blob(C.byref(self.t), FMT[self.fmt][0], self.blob.ctypes.data, self.M, self.K),
                  "packed (store)")
            return
        self.M, self.K = w.shape
        self.fmt = fmt
        self.cols = np.array(sorted(keep_cols or []), np.int64)
        self.wc = None
        if len(self.cols):
            self.wc = np.ascontiguousarray(R.bf16(np.ascontiguousarray(w[:, self.cols])).reshape(self.M, -1))
            w = np.array(w, np.uint16)
            w[:, self.cols] = 0
        blob, self.rel_w = quant(w, fmt)
        self.blob = np.frombuffer(blob, np.uint8).copy()
        self.nbytes = self.blob.nbytes + (0 if self.wc is None else self.M * len(self.cols) * 2 + len(self.cols) * 4)
        self.t = R.VzTensor()
        R.chk(LIB.vz_tensor_from_blob(C.byref(self.t), FMT[fmt][0], self.blob.ctypes.data, self.M, self.K), "packed")

    def dequant(self):
        d = I.dequant(self.blob.tobytes(), FMT[self.fmt][0], (self.M, self.K))
        if self.wc is not None:
            d = np.array(d)
            d[:, self.cols] = self.wc
        return d

    def __call__(self, x):
        x = np.ascontiguousarray(x, np.float32)
        xk = x
        if self.wc is not None:
            xk = x.copy()
            xk[:, self.cols] = 0
        y = np.empty((x.shape[0], self.M), np.float32)
        LIB.vz_matmul(C.byref(self.t), R.P(xk), x.shape[0], R.P(y))
        if self.wc is not None:
            y += x[:, self.cols] @ self.wc.T
        return y


# ---------------------------------------------------------------------------------------------------------------- store
class PackStore:
    """one-time packed copy of the dense weights on the (external) SSD, so a token reads 8.5 / 4.5-bit weights instead
    of BF16 and pays no quantisation.  One file per tensor:
        [0,64)      header: b"VZPK1\\0\\0\\0", u32 fmt (0 q8 / 1 q4), u32 M, u32 K, u32 ncols, f64 rel_w, u64 blob_len
        [64, ...)   ncols x i32 outlier columns, then M x ncols BF16 bits of those columns (the exact copy)
        [4096k,...) blob in the VZM layout (4096-aligned: mmap / O_DIRECT friendly, 64-aligned for vz_matmul)
    Written to <file>.part, fsync'd, then renamed (a crash never leaves a half file under the final name); the SHA-256
    of every file is recorded in <file>.sha256 and checked by verify() (and on load when verify_on_load)."""

    HDR = 64
    ALIGN = 4096

    def __init__(self, root, verify_on_load=False, preload=True):
        """preload: read the whole file into RAM in get() (the model calls get() from its one-layer-ahead prefetch
        thread, so the SSD read overlaps compute); False = mmap (pages read on first touch, inside the kernel call).
        verify_on_load costs a full SHA-256 per tensor per token; verify() / verify_all() is the explicit check after a
        copy or a reboot."""
        self.root = root
        self.verify_on_load = verify_on_load
        self.preload = preload
        os.makedirs(root, exist_ok=True)

    def path(self, name):
        return os.path.join(self.root, name.replace("/", "_") + ".vzp")

    def has(self, name):
        p = self.path(name)
        return os.path.exists(p) and os.path.exists(p + ".sha256")

    def put(self, name, pk):
        import hashlib
        import struct
        cols = np.asarray(pk.cols, np.int32)
        wc = b"" if pk.wc is None else np.ascontiguousarray(
            (pk.wc.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)).tobytes()   # exact: wc came from BF16
        head = struct.pack("<8sIIIIdQ", b"VZPK1\0\0\0", FMT[pk.fmt][1], pk.M, pk.K, len(cols), pk.rel_w,
                           pk.blob.nbytes)
        head += b"\0" * (self.HDR - len(head))
        meta = head + cols.tobytes() + wc
        pad = (-len(meta)) % self.ALIGN
        p = self.path(name)
        h = hashlib.sha256()
        with open(p + ".part", "wb") as f:
            for part in (meta, b"\0" * pad, pk.blob.tobytes()):
                f.write(part)
                h.update(part)
            f.flush()
            os.fsync(f.fileno())
        os.replace(p + ".part", p)
        with open(p + ".sha256.part", "w") as f:
            f.write(h.hexdigest() + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(p + ".sha256.part", p + ".sha256")
        return os.path.getsize(p)

    def verify(self, name):
        import hashlib
        p = self.path(name)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(64 << 20), b""):
                h.update(b)
        with open(p + ".sha256") as f:
            return h.hexdigest() == f.read().strip()

    def get(self, name):
        import struct
        p = self.path(name)
        if self.verify_on_load and not self.verify(name):
            raise IOError(f"pack store: SHA-256 mismatch for {p}")
        if self.preload:
            mm = np.empty(os.path.getsize(p), np.uint8)
            with open(p, "rb", buffering=0) as f:
                n = f.readinto(memoryview(mm))
            if n != mm.size:
                raise IOError(f"pack store: short read in {p}")
        else:
            mm = np.memmap(p, np.uint8, "r")
        magic, fmt, M, K, nc, rel_w, blen = struct.unpack("<8sIIIIdQ", bytes(mm[:40])) if mm.size >= self.HDR else (b"", 9, 0, 0, 0, 0.0, 0)
        if magic != b"VZPK1\0\0\0" or fmt not in (0, 1):
            raise IOError(f"pack store: bad header in {p}")
        fmt = "q4" if fmt else "q8"
        o = self.HDR
        cols = np.frombuffer(mm[o:o + 4 * nc], np.int32).astype(np.int64)
        o += 4 * nc
        wc = None
        if nc:
            wc = R.bf16(np.frombuffer(mm[o:o + 2 * M * nc], np.uint16)).reshape(M, nc).astype(np.float32)
            o += 2 * M * nc
        o += (-o) % self.ALIGN
        if o + blen != mm.size:
            raise IOError(f"pack store: size mismatch in {p}")
        blob = mm[o:o + blen]
        return Packed(None, fmt, _stored=(fmt, M, K, cols, wc, blob, rel_w))

    def names(self):
        return sorted(f[:-4] for f in os.listdir(self.root) if f.endswith(".vzp"))

    def verify_all(self):
        """{file name: True / False}; a missing .sha256 (interrupted write) counts as False"""
        out = {}
        for n in self.names():
            out[n] = os.path.exists(os.path.join(self.root, n + ".vzp.sha256")) and self.verify(n)
        return out


def packable(name, shape):
    """dense 2-D BF16 weights with K % 64 == 0 are packed; vectors, norms, conv kernels, F32 tensors stay as they are"""
    return len(shape) == 2 and shape[0] > 1 and shape[1] % 64 == 0 and not name.endswith(("_conv1d.weight",))


# ---------------------------------------------------------------------------------------------------------------- model
KEEP_BF16 = ("block_sparse_moe.gate.weight",      # router: exact expert selection (Q8 flipped 1 of 16 in some tokens)
             "self_attn.kv_b_proj.weight",         # used directly (absorbed MLA attention), not through mm
             "_conv1d.weight")


class LazyPacked:
    """a streamed BF16 matrix that is packed on its first use (outlier channels calibrated on that first input)"""

    def __init__(self, name, bits):
        self.name, self.bits = name, bits
        self.shape, self.dtype, self.nbytes = bits.shape, bits.dtype, bits.nbytes


def q_bytes(shape, fmt, keep=8):
    """bytes of one packed tensor (VZM layout + outlier columns), as Packed.nbytes would report"""
    M, K = shape
    G = K // 64
    codes = M * K // 2 if fmt == "q4" else M * K
    pad = lambda n: (n + 63) // 64 * 64  # noqa: E731
    return pad(codes) + 2 * pad(M * G * 2) + M * keep * 2 + keep * 4


def plan_residency(model, budget_bytes, fmt="q8", keep=8):
    """SPEED-R1: which packed dense tensors stay in RAM for the whole generation (read once, never again).
    Every dense tensor is used exactly once per token, so each resident byte saves one byte of reads per token,
    whatever tensor it is; experts measured far lower (10-15 % hit rate, docs/KIMI_SPEED_BOTTLENECKS.md section 4).
    Tensor KINDS are pinned across all layers (largest saving per kind first that still fits), then the rest of the
    budget is filled layer by layer, so every layer streams a similar share (keeps the I/O / compute pipeline even)."""
    import re
    kinds = {}
    for l in range(model.L):
        for n in model.layer_names(l):
            t = model.hub.info(n)
            if t["dtype"] == "BF16" and packable(n, t["shape"]) and not any(n.endswith(k) for k in KEEP_BF16):
                kinds.setdefault(re.sub(r"layers\.\d+\.", "layers.*.", n), []).append((n, q_bytes(t["shape"], fmt, keep)))
    chosen, used = [], 0
    for k, lst in sorted(kinds.items(), key=lambda kv: -sum(b for _, b in kv[1])):
        tot = sum(b for _, b in lst)
        if used + tot <= budget_bytes:
            chosen += [n for n, _ in lst]
            used += tot
    for k, lst in sorted(kinds.items(), key=lambda kv: -sum(b for _, b in kv[1])):
        for n, b in lst:
            if n not in chosen and used + b <= budget_bytes:
                chosen.append(n)
                used += b
    total = sum(b for lst in kinds.values() for _, b in lst)
    return set(chosen), dict(budget_bytes=budget_bytes, resident_bytes=used, dense_packed_bytes=total,
                             resident_tensors=len(chosen), resident_share=round(used / max(total, 1), 4))


class KimiPacked(R.KimiReal):
    """KimiReal with every dense BF16 matrix (except KEEP_BF16) executed as VOID Q8G64 / Q4G64 + outlier split.
    The outlier channels of each tensor are calibrated on its FIRST input (the prompt / prefill forward) and reused for
    every later token, as the one-time SSD pack would store them. Packing happens here on the fly because this machine
    has no disk for a packed copy; quant time is reported separately (it is a one-time cost on the target)."""

    def __init__(self, fmt="q8", keep=8, store=None, resident_gb=0.0, fmt_map=None, **kw):
        """store: a PackStore; tensors already in it are read from it (the BF16 original is NOT fetched), the others
        are packed on first use and written to it.
        fmt_map: VOID ADAPTIVE PRECISION — optional {regex: 'q4'|'q8'}; the first pattern matching a tensor name sets
        its format, others use `fmt` (per-tensor Q4 / Q8 chosen by measured sensitivity)."""
        super().__init__(**kw)
        self.fmt, self.keep, self.store = fmt, keep, store
        import re as _re
        self.fmt_map = [(_re.compile(k), v) for k, v in (fmt_map or {}).items()]
        self.cols = {}
        self.resident = {}                           # name -> Packed kept in RAM across tokens (SPEED-R1)
        self.pin, self.rplan = (plan_residency(self, int(resident_gb * 2 ** 30), fmt, keep) if resident_gb > 0
                                else (set(), None))
        self.pstat = dict(packed_matrices=0, bf16_bytes=0, packed_bytes=0, quant_s=0.0, kernel_s=0.0,
                          store_hits=0, store_writes=0, store_bytes_written=0, store_load_s=0.0,
                          resident_hits=0, resident_hit_bytes=0)

    def fmt_for(self, n):
        for rx, f in self.fmt_map:
            if rx.search(n):
                return f
        return self.fmt

    def _want_pack(self, n):
        t = self.hub.info(n)
        return t["dtype"] == "BF16" and packable(n, t["shape"]) and not any(n.endswith(k) for k in KEEP_BF16)

    def fetch(self, names):
        import time
        res = {n: self.resident[n] for n in names if n in self.resident}
        if res:
            self.pstat["resident_hits"] += len(res)
            self.pstat["resident_hit_bytes"] += sum(v.nbytes for v in res.values())
            names = [n for n in names if n not in res]
        out = self._fetch(names) if names else {}
        out.update(res)
        return out

    def _fetch(self, names):
        import time
        stored = {}
        if self.store is not None:
            t = time.time()
            for n in names:
                if self._want_pack(n) and self.store.has(n):
                    stored[n] = self.store.get(n)
                    if stored[n].fmt != self.fmt_for(n):
                        raise ValueError(f"pack store holds {stored[n].fmt} for {n}, run asked for {self.fmt_for(n)}")
            self.pstat["store_hits"] += len(stored)
            self.pstat["store_load_s"] += time.time() - t
        out = super().fetch([n for n in names if n not in stored]) if len(stored) < len(names) else {}
        for n, v in stored.items():
            if n in self.pin:
                self.resident[n] = v
        out.update(stored)
        for n, v in out.items():
            if (isinstance(v, np.ndarray) and v.dtype == np.uint16 and packable(n, v.shape)
                    and not any(n.endswith(k) for k in KEEP_BF16)):
                out[n] = LazyPacked(n, v)
        return out

    def mm(self, x, w, rows=2048):
        import time
        if isinstance(w, Packed):                    # read from the pack store
            t = time.time()
            y = w(x)
            self.pstat["kernel_s"] += time.time() - t
            self.pstat["packed_bytes"] += w.nbytes
            return y
        if not isinstance(w, LazyPacked):
            return R.KimiReal.mm(x, w, rows)
        if w.name not in self.cols:
            self.cols[w.name] = outlier_channels(x, self.keep) if self.keep else []
        t = time.time()
        p = Packed(w.bits, self.fmt_for(w.name), self.cols[w.name])
        t1 = time.time()
        y = p(x)
        t2 = time.time()
        s = self.pstat
        s["packed_matrices"] += 1
        s["bf16_bytes"] += w.nbytes
        s["packed_bytes"] += p.nbytes
        s["quant_s"] += t1 - t
        s["kernel_s"] += t2 - t1
        if self.store is not None:
            s["store_bytes_written"] += self.store.put(w.name, p)
            s["store_writes"] += 1
        if w.name in self.pin:
            p.name = w.name
            self.resident[w.name] = p
        return y
