#!/usr/bin/env python3
"""VOID ZERO — analytic projection model (Optimization Engine planner, v0).

This is a MODEL, not a measurement. It is calibrated against the measured 24 GB streaming
runs (docs/04-prototype-results.md) and then used to extrapolate to the 2 TB target.

Per sweep (one pass of every *touched* weight byte):
    t_io   = bytes_from_storage / BW_storage + bytes_from_ram / BW_ram
    t_comp = weight_ops * B / R_compute            (1 weight-op = 1 multiply-accumulate)
    t_sweep ~= max(t_io, t_comp)                    (I/O and compute overlapped)
    tokens/s = useful_tokens_per_sweep / t_sweep

useful_tokens_per_sweep:
    batch of B independent requests  -> B
    speculative verify of k drafts   -> (1 - a^(k+1)) / (1 - a)   (Leviathan et al., 2023),
                                        a = per-token acceptance rate (must be MEASURED per model)

Usage:
    python3 tools/vz_project.py                 # print the scenario tables used in the docs
    python3 tools/vz_project.py --validate      # compare model vs measured 24 GB runs
"""
import argparse

GB = 1e9
TB = 1e12

# --- measured on the prototype host (see docs/04): edit after re-running on new hardware
MEASURED = {
    "storage_bw": 2.7 * GB,      # vz_stream run, B=1 (storage-bound) on the 24 GB file; raw `bw` gave 1.0-1.6
    "ram_bw": 43.9 * GB,         # vz_bench membw
    "r_compute": 215e9,          # weight-op/s, mac4n inside vz_stream at B=64..128 (compute-bound)
}

# --- vendor/spec-sheet figures (NOT measured here); used only for what-if rows
STORAGE_SPECS = {
    "USB 3.2 Gen2 external SSD (~1.0 GB/s)": 1.0 * GB,
    "this VM's disk (measured, 2.7 GB/s)": 2.7 * GB,
    "PCIe 4.0 x4 NVMe (~7 GB/s)": 7.0 * GB,
    "PCIe 5.0 x4 NVMe (~14 GB/s)": 14.0 * GB,
    "4x PCIe 5.0 NVMe RAID-0 (~50 GB/s)": 50.0 * GB,
}


def sweep_time(bytes_storage, bytes_ram, weight_ops, B, bw_s, bw_r, r_c):
    t_io = bytes_storage / bw_s + bytes_ram / bw_r
    t_c = weight_ops * B / r_c
    return max(t_io, t_c), t_io, t_c


def spec_tokens(k, a):
    if k == 0:
        return 1.0
    return (1 - a ** (k + 1)) / (1 - a)


# measured sweep times (s) from docs/04, two independent runs where available
MEASURED_SWEEPS = {1: (8.456, 8.836), 8: (10.646, 10.874), 32: (10.734, 10.516), 64: (14.550, 13.649),
                   128: (28.854,), 256: (68.585,)}


def validate():
    d, L = 8192, 715
    params = d * d * L
    bytes_ = 33587200 * L
    print("model vs measurement, 24.0 GB synthetic 4-bit model (48.0 B weights)")
    print(f"{'B':>4} {'pred s':>8} {'meas s':>16} {'err':>7}  bound")
    for B, meas in MEASURED_SWEEPS.items():
        t, tio, tc = sweep_time(bytes_, 0, params, B, MEASURED["storage_bw"], MEASURED["ram_bw"],
                                MEASURED["r_compute"])
        m = sum(meas) / len(meas)
        ms = "/".join(f"{x:.2f}" for x in meas)
        print(f"{B:>4} {t:>8.2f} {ms:>16} {100 * (t - m) / m:>6.0f}%  {'storage' if tio >= tc else 'compute'}")


def scenarios():
    file_bytes = 2 * TB
    print("=== Target: 2 TB model file, dense, every weight touched per token ===")
    for fmt, bpw in (("FP16 (2 B/weight)", 2.0), ("INT8 (1 B/weight)", 1.0), ("4-bit (0.5 B/weight)", 0.5)):
        params = file_bytes / bpw
        print(f"\n-- file stored as {fmt}: {params / 1e12:.1f} T parameters; "
              f"{2 * params / 1e12:.1f} TFLOP (= {params / 1e12:.1f} T MAC) per token")
        print(f"{'storage':<40} {'B=1 s/token':>12} {'B*':>6} {'best tok/s (B=B*)':>18}")
        for name, bw in STORAGE_SPECS.items():
            t1, _, _ = sweep_time(file_bytes, 0, params, 1, bw, MEASURED["ram_bw"], MEASURED["r_compute"])
            b_star = MEASURED["r_compute"] * bpw / bw   # batch where compute time == I/O time
            bs = max(1, int(b_star))
            tb, _, _ = sweep_time(file_bytes, 0, params, bs, bw, MEASURED["ram_bw"], MEASURED["r_compute"])
            print(f"{name:<40} {t1:>12.1f} {b_star:>6.1f} {bs / tb:>18.4f}")

    print("\n=== Sparse access (MoE / activation sparsity): only a fraction of bytes per token ===")
    print("(2 TB 4-bit file; fraction values are illustrative, real ones depend on the model)")
    print(f"{'active fraction':>16} {'NVMe5 s/token':>14} {'4xNVMe5 s/token':>16} {'USB s/token':>12}")
    for f in (1.0, 0.1, 0.05, 0.02):
        row = []
        for bw in (14 * GB, 50 * GB, 1.0 * GB):
            t, _, _ = sweep_time(file_bytes * f, 0, file_bytes / 0.5 * f, 1, bw, MEASURED["ram_bw"],
                                 MEASURED["r_compute"])
            row.append(t)
        print(f"{f:>16.2f} {row[0]:>14.2f} {row[1]:>16.2f} {row[2]:>12.1f}")

    print("\n=== Speculative verify: expected tokens per sweep for k drafts, acceptance a ===")
    print(f"{'k':>4} " + " ".join(f"{'a=' + str(a):>8}" for a in (0.5, 0.7, 0.8, 0.9)))
    for k in (0, 1, 4, 8, 16, 32, 64):
        print(f"{k:>4} " + " ".join(f"{spec_tokens(k, a):>8.2f}" for a in (0.5, 0.7, 0.8, 0.9)))
    print("note: tokens/sweep saturates at 1/(1-a); a linear chain of drafts cannot use a large B*.")
    print("      tree drafts (SpecExec-style) raise the ceiling; acceptance must be measured per model.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()
    validate() if args.validate else scenarios()
