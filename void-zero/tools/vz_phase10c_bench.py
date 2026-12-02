#!/usr/bin/env python3
"""Phase 10C measurements on a SIMULATED external volume (ext4 image on a loop device on this VM's virtual disk).
Not a physical SSD: the numbers describe the software path only. The system page cache is NOT dropped (phase 8.1
rule); only the model file's own pages are evicted with posix_fadvise(DONTNEED) before the cold run.

    sudo python3 tools/vz_phase10c_bench.py results/phase10/10C/sim_volume_bench.json
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_external as X  # noqa: E402
import vz_lib  # noqa: E402
from voidc.voidc import compile_source  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sh(*c):
    return subprocess.run(c, capture_output=True, text=True)


def evict(path):
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def main(out):
    work = tempfile.mkdtemp(prefix="vz_extbench_", dir="/home/user")
    img, mnt = work + "/v.img", work + "/mnt"
    os.mkdir(mnt)
    sh("truncate", "-s", "1500M", img)
    sh("mkfs.ext4", "-q", img)
    loop = sh("losetup", "-f", "--show", img).stdout.strip()
    res = dict(note="SIMULATED volume: ext4 image on a loop device backed by the VM's virtio disk. Not a physical SSD.")
    try:
        sh("mount", loop, mnt)
        model = mnt + "/qwen/model.vzm"
        os.makedirs(os.path.dirname(model))
        shutil.copyfile("/home/user/models/vzm/qwen2.5-0.5b-q4.vzm", model)
        os.sync()
        p = subprocess.run([sys.executable, os.path.join(ROOT, "tools/vz_storage_bench.py"), "--target-dir", mnt, "--label",
                            "simulated-loop-ext4", "--kind", "virtual", "--size-mb", "512", "--quick", "--thermal-seconds", "5",
                            "--allow-rootfs", "--out", work + "/storage.json"], capture_output=True, text=True)
        if p.returncode:
            res["storage_error"] = p.stderr[-500:]
        else:
            st = json.load(open(work + "/storage.json"))["tests"]
            res["storage"] = dict(seq_GBps=st["1_sequential_4MiB_qd1"]["GBps"], rand4k_iops=st["2_random_4KiB_qd1"]["iops"],
                                  rand4k_p50_ms=st["2_random_4KiB_qd1"]["lat_ms"]["50"],
                                  rand4k_p99_ms=st["2_random_4KiB_qd1"]["lat_ms"]["99"],
                                  expert_block_qd8_GBps=st["6_void_zero_sizes"][1]["GBps"])
        t = time.time()
        idx = X.index(mnt)
        res["index_seconds"] = time.time() - t
        res["index_bytes_internal"] = os.path.getsize(idx["index_file"])
        vzx = work + "/q.vzx"
        compile_source(open(ROOT + "/lang/qwen2.void").read(), vzx, model_override=model)
        ids = np.load("/home/user/models/data/qwen_eval.npy")[:120].tolist()
        for plan in ((0, 0), (24, 0)):
            evict(model)
            s = X.ResilientSession(model, plan=plan, vzx=vzx, max_seq=256)
            s.m.reset_stats()
            t0 = time.time()
            s.step(ids[:64])
            t1 = time.time()
            for tk in ids[64:96]:
                s.step([tk])
            t2 = time.time()
            m = s.m.stats()
            r = dict(plan_dense_resident=plan[0], prefill_tok_s=64 / (t1 - t0), decode_tok_s=32 / (t2 - t1),
                     bytes_read_per_token=m["bytes_read"] / 96, dense_hits=m["dense_hits"], dense_misses=m["dense_misses"],
                     engine_mem_mb=s.m.engine_mem() / 2**20)
            if plan == (0, 0):
                sh("umount", "-l", mnt)
                vz_lib.Model.inject_fault(1, 10 ** 6)
                t3 = time.time()
                try:
                    s.step([ids[96]])
                except X.Disconnected:
                    pass
                t4 = time.time()
                vz_lib.Model.inject_fault(1, 0)
                sh("mount", loop, mnt)
                t5 = time.time()
                s.resume(30)
                r.update(error_detect_s=t4 - t3, resume_s=time.time() - t5, replayed_tokens=96)
            res.setdefault("runs", []).append(r)
            s.close()
    finally:
        vz_lib.Model.inject_fault(1, 0)
        sh("umount", "-l", mnt)
        sh("losetup", "-d", loop)
        shutil.rmtree(work, ignore_errors=True)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
