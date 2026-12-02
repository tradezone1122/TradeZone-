#!/usr/bin/env python3
"""CPU baseline for GEMV/GEMM (phase 8.1 step 6): NumPy float32 matmul (OpenBLAS), same shapes and regimes as
build/vz_compute_bench (hot = one matrix reused; cold = cycling through a pool larger than the LLC)."""
import json
import sys
import time

import numpy as np

M, K = 1024, 2048
out = []
cfg = np.show_config(mode="dicts") if hasattr(np, "show_config") else {}
blas = str(cfg.get("Build Dependencies", {}).get("blas", {}).get("name", "?")) if isinstance(cfg, dict) else "?"
for T in (1, 4, 16, 64):
    for pool_mb in (0, 2048):
        P = max(1, (pool_mb << 20) // (M * K * 4))
        Ws = [np.random.default_rng(i).standard_normal((M, K), dtype=np.float32) for i in range(P)]
        X = np.random.default_rng(99).standard_normal((K, T), dtype=np.float32)
        for W in Ws[:4]:
            W @ X
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < 1.5 or n < 8:
            Ws[n % P] @ X
            n += 1
        dt = time.perf_counter() - t0
        out.append(dict(mode="hot" if P == 1 else "cold", dtype="f32 numpy/" + blas, M=M, K=K, T=T, pool_matrices=P,
                        us_per_call=dt / n * 1e6, us_per_token=dt / n / T * 1e6, GMACs=n * M * K * T / dt / 1e9,
                        weight_GBps=n * M * K * 4 / dt / 1e9))
        print(json.dumps(out[-1]))
        del Ws
