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

    def __init__(self, w, fmt, keep_cols=None):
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


class KimiPacked(R.KimiReal):
    """KimiReal with every dense BF16 matrix (except KEEP_BF16) executed as VOID Q8G64 / Q4G64 + outlier split.
    The outlier channels of each tensor are calibrated on its FIRST input (the prompt / prefill forward) and reused for
    every later token, as the one-time SSD pack would store them. Packing happens here on the fly because this machine
    has no disk for a packed copy; quant time is reported separately (it is a one-time cost on the target)."""

    def __init__(self, fmt="q8", keep=8, **kw):
        super().__init__(**kw)
        self.fmt, self.keep = fmt, keep
        self.cols = {}
        self.pstat = dict(packed_matrices=0, bf16_bytes=0, packed_bytes=0, quant_s=0.0, kernel_s=0.0)

    def fetch(self, names):
        out = super().fetch(names)
        for n, v in out.items():
            if (isinstance(v, np.ndarray) and v.dtype == np.uint16 and packable(n, v.shape)
                    and not any(n.endswith(k) for k in KEEP_BF16)):
                out[n] = LazyPacked(n, v)
        return out

    def mm(self, x, w, rows=2048):
        if not isinstance(w, LazyPacked):
            return R.KimiReal.mm(x, w, rows)
        import time
        if w.name not in self.cols:
            self.cols[w.name] = outlier_channels(x, self.keep) if self.keep else []
        t = time.time()
        p = Packed(w.bits, self.fmt, self.cols[w.name])
        t1 = time.time()
        y = p(x)
        t2 = time.time()
        s = self.pstat
        s["packed_matrices"] += 1
        s["bf16_bytes"] += w.nbytes
        s["packed_bytes"] += p.nbytes
        s["quant_s"] += t1 - t
        s["kernel_s"] += t2 - t1
        return y
