#!/usr/bin/env python3
"""S3: MXFP4 kernel speed vs Q4G64 / Q8G64 / F32 on this CPU (vz_matmul, same matrices, interleaved repetitions).

Reports the median of interleaved runs per (dtype, shape, T) and the weight bytes per call. CPU measurements of the
software kernels, not VOID hardware.

    python3 tools/vz_mxfp4_bench.py --out results/s3/kernel_speed.json
"""
import argparse
import ctypes as C
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_import as I  # noqa: E402
import vz_lib  # noqa: E402

DT = {"f32": 0, "q8g64": 1, "q4g64": 2, "mxfp4": 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=7)
    a = ap.parse_args()
    L = C.CDLL(vz_lib.LIB_PATH)
    L.vz_matmul_blob.argtypes = [C.c_int, C.c_char_p, C.c_int, C.c_int, C.POINTER(C.c_float), C.c_int, C.POINTER(C.c_float)]
    rng = np.random.default_rng(0)
    rows = []
    for (M, K) in [(2048, 2048), (1024, 2048), (4096, 4096)]:
        w = rng.standard_normal((M, K)).astype(np.float32)
        blobs = {"f32": I.pad64(w.tobytes()), "q8g64": I.quant_q8(w)[0], "q4g64": I.quant_q4(w)[0],
                 "mxfp4": I.quant_mxfp4(w)[0]}
        bufs = {k: C.create_string_buffer(v, len(v)) for k, v in blobs.items()}
        for T in (1, 8):
            X = rng.standard_normal((T, K)).astype(np.float32)
            Y = np.empty((T, M), np.float32)
            xp, yp = X.ctypes.data_as(C.POINTER(C.c_float)), Y.ctypes.data_as(C.POINTER(C.c_float))
            times = {k: [] for k in blobs}
            n = max(1, int(2e8 / (M * K)))                       # calls per sample
            for k in blobs:
                L.vz_matmul_blob(DT[k], bufs[k], M, K, xp, T, yp)   # warm-up
            for _ in range(a.reps):
                for k in blobs:                                  # interleaved
                    t0 = time.perf_counter()
                    for _ in range(n):
                        L.vz_matmul_blob(DT[k], bufs[k], M, K, xp, T, yp)
                    times[k].append((time.perf_counter() - t0) / n)
            for k in blobs:
                med = float(np.median(times[k]))
                rows.append(dict(dtype=k, M=M, K=K, T=T, median_s=med, min_s=min(times[k]), max_s=max(times[k]),
                                 weight_bytes=len(blobs[k]), weight_GBps=len(blobs[k]) / med / 1e9,
                                 GFLOPs=2 * M * K * T / med / 1e9))
                print(f"{k:6s} {M}x{K} T={T}: {med * 1e3:8.3f} ms  {len(blobs[k]) / med / 1e9:6.1f} GB/s")
    res = dict(host=platform.processor() or platform.machine(), threads=os.environ.get("OMP_NUM_THREADS", "default"),
               reps=a.reps, rows=rows,
               note="MXFP4 kernel uses fp32 activations (no activation quantisation), LUT via vpermps; Q4/Q8 use "
                    "int8 activations + VNNI. CPU software kernels, not VOID hardware.")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
