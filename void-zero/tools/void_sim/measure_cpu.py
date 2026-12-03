#!/usr/bin/env python3
"""S2: measure the kernel cost curve of THIS machine's CPU for the simulator's CPU presets (MEASURED microbenchmarks only).

    python3 tools/void_sim/measure_cpu.py --out results/s2/cpu_kernel_curve.json

Three tables, all from build/vz_compute_bench on random matrices with a cold pool (weights stream from DRAM):
  size_us : dtype x matrix size at T = 1, all threads on one matrix (row-parallel kernel)          -> dense instructions
  us      : dtype x T at 1024 x 2048, all threads                                                   -> T ratio
  conc_us : Q4 / Q8 expert shapes, n threads at once, each single-threaded on its own matrix, per T -> expert-parallel
            dispatch regions (the runtime runs one expert per thread when T <= VZ_RT_PAR_T)
Nothing here is taken from model-level runs; the model-level times are only used afterwards to CHECK the simulator.
"""
import argparse, json, os, platform, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BENCH = os.path.join(ROOT, "build", "vz_compute_bench")
BASE = 1024 * 2048
SIZES = [(1024, 2048), (2048, 2048), (4096, 2048), (8192, 2048), (16384, 2048), (50304, 2048), (151936, 896)]


def run(args, env=None):
    out = subprocess.run([BENCH] + [str(a) for a in args], capture_output=True, text=True, check=True,
                         env={**os.environ, **(env or {})}).stdout
    return json.loads(out.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--secs", type=float, default=1.5)
    ap.add_argument("--pool", type=int, default=3072)
    a = ap.parse_args()
    thr = os.cpu_count()
    env = {"OMP_NUM_THREADS": str(thr)}
    res = dict(label="MEASURED kernel microbenchmarks (random matrices, cold pool)", host=platform.processor() or platform.machine(),
               cpu=open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": "), threads=thr,
               shape_elems=BASE, floor_us=25.0, size_us={}, us={}, conc_us={}, raw=[])
    for dt in (2, 1, 0):
        pts = []
        for M, K in SIZES:
            r = run([dt, M, K, 1, a.pool, a.secs], env); res["raw"].append(r)
            pts.append([M * K / BASE, r["us_per_call"]])
            print(dt, M, K, r["us_per_call"], file=sys.stderr)
        res["size_us"][dt] = sorted(pts)
        res["us"][dt] = {}
        for T in (1, 4, 16, 64):
            r = run([dt, 1024, 2048, T, a.pool, a.secs], env); res["raw"].append(r)
            res["us"][dt][T] = r["us_per_call"]
    for dt in (2, 1):
        res["conc_us"][dt] = {}
        for M, K in ((1024, 2048), (2048, 1024)):
            key = f"{M}x{K}"
            res["conc_us"][dt][key] = {}
            for n in range(1, thr + 1):
                res["conc_us"][dt][key][n] = {}
                for T in (1, 2, 4, 8, 16, 64):
                    r = run(["conc", dt, M, K, T, a.pool, a.secs, n]); res["raw"].append(r)
                    res["conc_us"][dt][key][n][T] = r["us_per_call_per_thread"]
                    print("conc", dt, key, n, T, r["us_per_call_per_thread"], file=sys.stderr)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
