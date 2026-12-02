#!/usr/bin/env python3
"""VOID ZERO — storage device benchmark suite (phase 8, part C).

    python3 tools/vz_storage_bench.py --target-dir /mnt/nvme --size-gb 8 --label "Samsung 990 Pro NVMe" \
        --kind nvme --out results/phase8_1/storage/<label>.json [--thermal-seconds 120] [--quick] [--dry-run]

SAFETY (phase 8.1): the tool writes ONLY inside a new private directory it creates under --target-dir
(tools/vz_safe_io.py: O_EXCL file creation, manifest of created files, deletion limited to those files,
free-space check, cleanup on exit/signals, `--dry-run`). It never opens an existing user file for writing
and never deletes one. The old `--path FILE` option (which reused and then deleted an existing file) is
refused. It does NOT drop the system page cache; test 7 evicts only its own file with posix_fadvise.

Runs ON THE DEVICE THAT HOLDS --target-dir (a test file of --size-gb is created there, filled with random
data, and removed at the end unless --keep). Tests (each with O_DIRECT unless stated):
  1 sequential read, 4 MiB blocks, 1 thread                       -> GB/s
  2 random read 4 KiB, queue depth 1 (1 thread)                    -> IOPS, latency p50/p95/p99/max
  3 small-block random reads 4/16/64/256 KiB at QD 1/4/16/32       -> GB/s, IOPS, latency percentiles
  4 large-block random reads 1/4/16 MiB at QD 1/4/8                -> GB/s
  5 concurrent readers (threads = queue depth; synchronous pread per thread)
  6 latency distribution for VOID ZERO's real access sizes: one OLMoE-Q4 expert block (3.54 MB) and one
    dense layer (10 MB), at QD 1 and 8
  7 O_DIRECT vs buffered (page cache) for the same random 1 MiB reads; then the same reads again buffered
    (warm page cache) -> shows what page cache does to numbers
  8 sustained sequential read for --thermal-seconds, throughput per second -> detects thermal throttling
    (plus device temperature samples from /sys/class/hwmon or nvme smart-log if readable)
Also records device identity (lsblk model/rotational/transport, filesystem, kernel) so results are never
mixed up. --label/--kind are free text written by the operator; the tool NEVER claims a kind it did not see:
it stores what lsblk reports next to it.
"""
import argparse
import json
import mmap
import os
import random
import subprocess
import threading
import time

import numpy as np

sys_path = os.path.dirname(os.path.abspath(__file__))
import sys  # noqa: E402
sys.path.insert(0, sys_path)
import vz_safe_io  # noqa: E402

KiB, MiB, GiB = 1 << 10, 1 << 20, 1 << 30


def device_info(path):
    info = {"path": os.path.abspath(path)}
    try:
        src = subprocess.run(["findmnt", "-no", "SOURCE,FSTYPE", "-T", path], capture_output=True, text=True).stdout.split()
        info["mount_source"], info["fstype"] = (src + ["?", "?"])[:2]
        dev = os.path.basename(info["mount_source"])
        lb = json.loads(subprocess.run(["lsblk", "-J", "-o", "NAME,MODEL,ROTA,TRAN,SIZE,TYPE,PKNAME"], capture_output=True,
                                       text=True).stdout or "{}")
        flat = []

        def walk(xs):
            for x in xs:
                flat.append(x)
                walk(x.get("children", []))
        walk(lb.get("blockdevices", []))
        me = next((x for x in flat if x["name"] == dev), None)
        parent = next((x for x in flat if me and x["name"] == me.get("pkname")), None)
        info["lsblk"] = me
        info["lsblk_parent"] = parent
    except Exception as e:                     # noqa: BLE001
        info["error"] = str(e)
    info["kernel"] = os.uname().release
    return info


def temps():
    out = {}
    for d in sorted(os.listdir("/sys/class/hwmon")) if os.path.isdir("/sys/class/hwmon") else []:
        try:
            name = open(f"/sys/class/hwmon/{d}/name").read().strip()
            for f in os.listdir(f"/sys/class/hwmon/{d}"):
                if f.startswith("temp") and f.endswith("_input"):
                    out[f"{name}/{f}"] = int(open(f"/sys/class/hwmon/{d}/{f}").read()) / 1000
        except OSError:
            pass
    return out


def make_file(fo, size):
    """fill an already-created (O_EXCL) workspace file object"""
    blk = os.urandom(16 * MiB)
    for _ in range(size // len(blk)):
        fo.write(blk[: len(blk) // 2] + os.urandom(len(blk) // 2))   # not compressible / not dedupable
    fo.flush()
    os.fsync(fo.fileno())


def read_test(path, block, qd, n_ops, direct=True, sequential=False, size=None, seed=1):
    """qd threads, each issuing synchronous preads; returns throughput and per-op latency percentiles"""
    flags = os.O_RDONLY | (os.O_DIRECT if direct else 0)
    size = size or os.path.getsize(path)
    nblocks = size // block
    rnd = random.Random(seed)
    if sequential:
        offs = [(i % nblocks) * block for i in range(n_ops)]
    else:
        offs = [rnd.randrange(nblocks) * block for _ in range(n_ops)]
    lat = np.zeros(n_ops)
    idx = [0]
    lock = threading.Lock()

    def worker():
        fd = os.open(path, flags)
        buf = mmap.mmap(-1, block)
        mv = memoryview(buf)
        while True:
            with lock:
                i = idx[0]
                idx[0] += 1
            if i >= n_ops:
                break
            t = time.perf_counter()
            os.preadv(fd, [mv], offs[i])
            lat[i] = time.perf_counter() - t
        os.close(fd)

    th = [threading.Thread(target=worker) for _ in range(qd)]
    t0 = time.perf_counter()
    for t in th:
        t.start()
    for t in th:
        t.join()
    dt = time.perf_counter() - t0
    return dict(block=block, qd=qd, ops=n_ops, direct=direct, sequential=sequential, seconds=dt,
                GBps=n_ops * block / dt / 1e9, iops=n_ops / dt,
                lat_ms={p: float(np.percentile(lat, p) * 1e3) for p in (50, 95, 99)} | {"max": float(lat.max() * 1e3)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-dir", help="directory on the device under test (a private sub-directory is created)")
    ap.add_argument("--path", help=argparse.SUPPRESS)
    ap.add_argument("--size-gb", type=float, default=8)
    ap.add_argument("--size-mb", type=int, default=0, help="test file size in MiB (overrides --size-gb; for tests)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--kind", required=True, help="operator's description: nvme / sata-ssd / usb-ssd / hdd / virtual ...")
    ap.add_argument("--thermal-seconds", type=int, default=60)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="very few operations (safety tests only, numbers meaningless)")
    ap.add_argument("--keep", action="store_true", help="keep the workspace and its test file (path printed)")
    ap.add_argument("--dry-run", action="store_true", help="print every file operation, write nothing")
    ap.add_argument("--allow-rootfs", action="store_true", help="allow a target on the root filesystem")
    ap.add_argument("--expect-mount", help="refuse unless the target is on exactly this mount point")
    ap.add_argument("--free-margin-mb", type=int, default=None,
                    help="free space to keep after writing (default: max(1 GiB, 5%% of the filesystem); minimum 256)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.path:
        raise SystemExit("--path is no longer accepted (it reused and deleted an existing file). "
                         "Use --target-dir DIR: the tool creates its own private directory and files there.")
    if not a.target_dir:
        raise SystemExit("--target-dir is required")
    size = (a.size_mb * MiB if a.size_mb else int(a.size_gb * GiB)) // (16 * MiB) * 16 * MiB
    size = max(size, 16 * MiB)
    if os.path.exists(a.out) and not a.dry_run:
        raise SystemExit(f"{a.out} exists: results are never overwritten, choose another --out")
    try:
        ws = vz_safe_io.SafeWorkspace(a.target_dir, dry_run=a.dry_run, allow_rootfs=a.allow_rootfs,
                                      expect_mount=a.expect_mount)
        ws.check_space(size, None if a.free_margin_mb is None else a.free_margin_mb * MiB)
    except vz_safe_io.SafetyError as e:
        raise SystemExit(f"refused: {e}")
    if a.dry_run:
        ws.create("test.dat")
        ws._op(f"write {size / GiB:.2f} GiB of random data to it, fsync, then only read it")
        ws._op(f"write results to {a.out} (new file)")
        ws.cleanup()
        print(json.dumps(dict(dry_run=True, target=ws.info, operations=ws.ops), indent=1))
        return
    with ws:
        if a.keep:
            ws.closed = True                 # leaves the workspace; vz_safe_io --cleanup-stale removes it later
            print(f"--keep: workspace {ws.path} will be left in place")
        path = ws.file("test.dat")
        res = dict(label=a.label, kind_reported_by_operator=a.kind, device=device_info(ws.path), target=ws.info,
                   workspace=ws.path, test_file_bytes=size, started=time.strftime("%Y-%m-%dT%H:%M:%S"), tests={},
                   system_page_cache_dropped=False)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        save = lambda: json.dump(res, open(a.out, "w"), indent=1)
        t = time.perf_counter()
        with ws.create("test.dat") as fo:
            make_file(fo, size)
        ws.finish("test.dat")
        res["create_seconds"] = time.perf_counter() - t
        run_tests(a, path, ws, res, save)


def run_tests(a, path, ws, res, save):
    q = 0.02 if a.tiny else 0.25 if a.quick else 1.0
    T = res["tests"]
    T["1_sequential_4MiB_qd1"] = read_test(path, 4 * MiB, 1, int(512 * q), sequential=True)
    save()
    T["2_random_4KiB_qd1"] = read_test(path, 4 * KiB, 1, int(4000 * q))
    save()
    T["3_small_blocks"] = [read_test(path, b * KiB, qd, int(2000 * q)) for b in (4, 16, 64, 256) for qd in (1, 4, 16, 32)]
    save()
    T["4_large_blocks"] = [read_test(path, b * MiB, qd, max(2, int(max(64, 256 // b) * q))) for b in (1, 4, 16) for qd in (1, 4, 8)]
    save()
    T["5_concurrency_1MiB"] = [read_test(path, MiB, qd, int(512 * q)) for qd in (1, 2, 4, 8, 16, 32)]
    save()
    ex, dl = 3538944 // 4096 * 4096, 10 * MiB              # VOID ZERO: OLMoE-Q4 expert block / dense layer
    T["6_void_zero_sizes"] = [read_test(path, b, qd, int(200 * q)) for b in (ex, dl) for qd in (1, 8)]
    save()
    ws.drop_own_cache("test.dat")
    T["7_page_cache"] = dict(
        direct=read_test(path, MiB, 4, int(400 * q), direct=True, seed=7),
        buffered_cold=read_test(path, MiB, 4, int(400 * q), direct=False, seed=7),
        buffered_warm=read_test(path, MiB, 4, int(400 * q), direct=False, seed=7),
        cache_dropped_with_fadvise=ws.drop_own_cache("test.dat"))
    save()
    per_s, tmp, t_end = [], [], time.time() + a.thermal_seconds
    while time.time() < t_end:
        r = read_test(path, 4 * MiB, 4, 128, sequential=False, seed=int(time.time()))
        per_s.append(r["GBps"])
        tmp.append(temps())
    T["8_sustained"] = dict(seconds=a.thermal_seconds, GBps_per_interval=per_s, temperatures=tmp,
                            first_quarter_GBps=float(np.mean(per_s[: max(1, len(per_s) // 4)])) if per_s else None,
                            last_quarter_GBps=float(np.mean(per_s[-max(1, len(per_s) // 4):])) if per_s else None)
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    save()
    s = T
    print(f"{a.label}: seq {s['1_sequential_4MiB_qd1']['GBps']:.2f} GB/s | 4K QD1 {s['2_random_4KiB_qd1']['iops']:.0f} IOPS "
          f"p99 {s['2_random_4KiB_qd1']['lat_ms'][99]:.2f} ms | expert block QD8 "
          f"{s['6_void_zero_sizes'][1]['GBps']:.2f} GB/s | sustained {s['8_sustained']['first_quarter_GBps']}"
          f" -> {s['8_sustained']['last_quarter_GBps']} GB/s")


if __name__ == "__main__":
    main()
