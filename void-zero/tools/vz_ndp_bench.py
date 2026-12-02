#!/usr/bin/env python3
"""VOID ZERO — near-data expert execution prototype benchmark (phase 8.1, step 4/6).

    python3 tools/vz_ndp_bench.py --out results/phase8_1/step6/ndp_bench.json

Each configuration runs in its own process (clean peak-RSS), same tokens (32 prefill + 64 teacher-forced
decode steps of WikiText-2), logits compared bit-for-bit with the RAM-mode engine at every step:
  ram            : whole model resident in the host (reference)
  stream_slotsN  : host streams layers from storage, N expert slots per layer (host holds the expert cache)
  ndp_uU         : host keeps dense layers resident and 1 (unused) expert slot per layer; the experts live in
                   the EMULATED near-data device (separate process, U banks) — only activations/results move
EMULATION: the device runs on the same 4 CPU cores and the same DRAM as the host, so its speed says nothing
about real near-data hardware; what is measured and transferable is: bytes over the host<->device interface,
host memory, host storage reads, correctness, and the host-side protocol overhead.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
VZM = "/home/user/models/vzm/olmoe-1b-7b-q4.vzm"
DATA = "/home/user/models/data/olmoe_en_wiki_eval.npy"


def hwm():
    out = {}
    for line in open("/proc/self/status"):
        if line.startswith(("VmHWM:", "VmRSS:")):
            out[line.split(":")[0]] = int(line.split()[1]) / 1024
    return out


def fp(x):
    return hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=12).hexdigest()


def one(cfg, steps):
    import vz_lib
    ids = np.load(DATA)[: 32 + steps + 1].tolist()
    dev = None
    if cfg == "ram":
        m = vz_lib.Model(VZM, mode=vz_lib.MODE_RAM, max_seq=128)
    else:
        m = vz_lib.Model(VZM, mode=vz_lib.MODE_STREAM, max_seq=128, lazy=True)
        L = m.h.n_layers
        if cfg.startswith("stream_slots"):
            m.set_plan([1] * L, [int(cfg[12:])] * L, True)
        else:
            m.set_plan([1] * L, [1] * L, True)
            dev = vz_lib.NDP(VZM, units=int(cfg.split("_u")[1]), max_t=64)
            m.set_offload(dev)
        m.preload()
    m.reset_stats()
    t0 = time.perf_counter()
    prints = [fp(m.forward(ids[:32], 0))]
    t_pre = time.perf_counter() - t0
    t1 = time.perf_counter()
    for i in range(steps):
        prints.append(fp(m.forward([ids[32 + i]], 32 + i)))
    dt = time.perf_counter() - t1
    st = m.stats()
    res = dict(config=cfg, prefill_s=t_pre, decode_tok_s=steps / dt, fingerprints=prints,
               host_storage_bytes_per_token=st["bytes_read"] / (steps + 32),
               host_expert_bytes_read=st["expert_bytes_read"], host_mem_expert_mb=st["mem_expert_bytes"] / 2**20,
               host_mem_dense_mb=st["mem_dense_bytes"] / 2**20, host=hwm())
    if dev:
        o, d = m.offload_stats(), dev.stats()
        res.update(interface_bytes_to_device_per_token=o["bytes_to_device"] / (steps + 1),
                   interface_bytes_from_device_per_token=o["bytes_from_device"] / (steps + 1),
                   offload_calls=o["calls"], fallbacks=o["fallbacks"], device=d,
                   host_wait_s=d["host_wait_s"], device_compute_s=d["device_compute_s"],
                   protocol_overhead_us_per_call=(d["host_wait_s"] - d["device_compute_s"]) / max(1, d["requests"]) * 1e6)
        m.set_offload(None)
        dev.close()
    m.close()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--configs", nargs="+", default=["ram", "stream_slots8", "stream_slots32", "ndp_u1", "ndp_u8"])
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.one:
        print(json.dumps(one(a.one, a.steps)))
        return
    runs = []
    for c in a.configs:
        p = subprocess.run([sys.executable, __file__, "--one", c, "--steps", str(a.steps)], capture_output=True, text=True)
        if p.returncode:
            runs.append(dict(config=c, error=p.stderr[-1500:]))
            continue
        runs.append(json.loads(p.stdout.strip().splitlines()[-1]))
        r = runs[-1]
        print(c, f"decode {r['decode_tok_s']:.2f} tok/s, host HWM {r['host']['VmHWM']:.0f} MB, "
                 f"storage {r['host_storage_bytes_per_token'] / 1e6:.1f} MB/token", file=sys.stderr)
    ref = next(r for r in runs if r["config"] == "ram")["fingerprints"]
    for r in runs:
        if "fingerprints" in r:
            r["logits_identical_steps"] = sum(x == y for x, y in zip(r["fingerprints"], ref))
            r["steps_total"] = len(ref)
            del r["fingerprints"]
    json.dump(dict(model=os.path.basename(VZM), steps=a.steps, emulation_note=__doc__.split("EMULATION:")[1].strip(),
                   runs=runs), open(a.out, "x"), indent=1)


if __name__ == "__main__":
    main()
