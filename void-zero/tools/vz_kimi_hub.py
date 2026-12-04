#!/usr/bin/env python3
"""VOID ZERO — streamed tensor reader for the REAL Kimi K3.1 checkpoint (moonshotai/Kimi-K3.1-Pro, pinned revision).

The checkpoint is 1.56 TB in 96 safetensors shards; this machine has ~4 GB of free disk. Instead of storing it, every
tensor is read on demand with HTTP range requests straight from the shard files of the pinned revision:
  * the 96 shard headers (safetensors JSON, ~77 MB) are fetched once into <meta>/hdr/ (`fetch_headers`);
  * a tensor = bytes [8 + header_len + data_offsets[0], 8 + header_len + data_offsets[1]) of its shard;
  * large tensors are split into CHUNK-byte ranges fetched in parallel; every read is length-checked against the
    header, and the SHA-256 of each tensor's bytes is recorded (`self.sha`) so runs can be compared byte for byte;
  * nothing is substituted: a failed read raises.
No weight is modified here. BF16 -> float32 is exact (bit shift); F32 / U8 are returned as stored.
"""
import concurrent.futures as cf
import hashlib
import json
import os
import struct
import threading
import time
import urllib.request

import numpy as np

REPO = "moonshotai/Kimi-K3.1-Pro"
REV = "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
NSHARD = 96
CHUNK = 32 << 20
META = os.environ.get("VZ_KIMI_META", "/home/user/models/kimi_meta")


def shard_name(i):
    return f"model-{i:05d}-of-{NSHARD:06d}.safetensors"


def url(name, rev=REV):
    return f"https://huggingface.co/{REPO}/resolve/{rev}/{name}"


def http_range(name, a, b, tries=6):
    """bytes [a, b] (inclusive) of a repository file; retried with backoff; length checked"""
    last = None
    for k in range(tries):
        try:
            r = urllib.request.Request(url(name), headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(r, timeout=300) as f:
                if f.status != 206:
                    raise IOError(f"HTTP {f.status} for a range request")
                d = f.read()
            if len(d) != b - a + 1:
                raise IOError(f"short read {len(d)} != {b - a + 1}")
            return d
        except Exception as e:  # noqa: BLE001 - network errors of any kind are retried, then raised
            last = e
            time.sleep(min(30, 2 ** k))
    raise IOError(f"range read failed for {name} [{a}, {b}]: {last}")


def fetch_headers(meta=META, threads=8):
    os.makedirs(os.path.join(meta, "hdr"), exist_ok=True)

    def one(i):
        n = shard_name(i)
        p = os.path.join(meta, "hdr", n + ".json")
        if not os.path.exists(p):
            L = struct.unpack("<Q", http_range(n, 0, 7))[0]
            h = json.loads(http_range(n, 8, 8 + L - 1))
            h["__header_len__"] = L
            with open(p + ".tmp", "w") as f:
                json.dump(h, f)
            os.replace(p + ".tmp", p)
        return n
    with cf.ThreadPoolExecutor(threads) as ex:
        return list(ex.map(one, range(1, NSHARD + 1)))


class KimiHub:
    def __init__(self, meta=META, threads=16):
        self.meta, self.threads = meta, threads
        self.T = {}
        hd = os.path.join(meta, "hdr")
        for fn in sorted(os.listdir(hd)):
            if not fn.endswith(".safetensors.json"):
                continue
            h = json.load(open(os.path.join(hd, fn)))
            base = 8 + h.pop("__header_len__")
            h.pop("__metadata__", None)
            for k, v in h.items():
                a, b = v["data_offsets"]
                self.T[k] = dict(shard=fn[:-5], dtype=v["dtype"], shape=v["shape"], off=base + a, n=b - a)
        self.sha, self.bytes, self.seconds, self.reads = {}, 0, 0.0, 0
        self.lock = threading.Lock()
        self.pool = cf.ThreadPoolExecutor(threads)
        self.bg = cf.ThreadPoolExecutor(1)

    def info(self, name):
        return self.T[name]

    def has(self, name):
        return name in self.T

    def _parts(self, name, lo=0, hi=None):
        t = self.T[name]
        hi = t["n"] if hi is None else hi
        return [(t["shard"], t["off"] + a, t["off"] + min(hi, a + CHUNK) - 1) for a in range(lo, hi, CHUNK)]

    def raw_many(self, names):
        """{name: bytes} for whole tensors, all ranges in parallel"""
        t0 = time.time()
        jobs = {n: [self.pool.submit(http_range, *p) for p in self._parts(n)] for n in names}
        out = {}
        for n, fs in jobs.items():
            d = b"".join(f.result() for f in fs)
            if len(d) != self.T[n]["n"]:
                raise IOError(f"{n}: {len(d)} bytes != header {self.T[n]['n']}")
            out[n] = d
            self.sha[n] = hashlib.sha256(d).hexdigest()
        with self.lock:
            self.bytes += sum(len(d) for d in out.values())
            self.reads += len(out)
            self.seconds += time.time() - t0
        return out

    def rows(self, name, ids):
        """selected rows of a 2-D tensor (e.g. embedding rows of the prompt tokens)"""
        t = self.T[name]
        rb = t["n"] // t["shape"][0]
        fs = [self.pool.submit(http_range, t["shard"], t["off"] + i * rb, t["off"] + (i + 1) * rb - 1) for i in ids]
        d = [f.result() for f in fs]
        with self.lock:
            self.bytes += rb * len(ids)
        return np.stack([self.decode_bytes(name, x, [t["shape"][1]]) for x in d])

    def decode_bytes(self, name, d, shape=None):
        t = self.T[name]
        shape = t["shape"] if shape is None else shape
        if t["dtype"] == "BF16":
            u = np.frombuffer(d, "<u2").astype(np.uint32) << 16
            return u.view(np.float32).reshape(shape)
        if t["dtype"] == "F32":
            return np.frombuffer(d, "<f4").reshape(shape).copy()
        if t["dtype"] == "U8":
            return np.frombuffer(d, np.uint8).reshape(shape)
        raise ValueError(f"{name}: dtype {t['dtype']} not handled")

    def get_many(self, names):
        raw = self.raw_many(names)
        return {n: self.decode_bytes(n, d) for n, d in raw.items()}

    def submit(self, names):
        """background fetch (returns a Future of get_many) — used to prefetch the next layer"""
        return self.bg.submit(self.get_many, list(names))

    def stats(self):
        return dict(bytes=self.bytes, reads=self.reads, seconds=round(self.seconds, 1),
                    MBps=round(self.bytes / max(self.seconds, 1e-9) / 1e6, 1))


if __name__ == "__main__":
    fetch_headers()
    h = KimiHub()
    print(len(h.T), "tensors", sum(t["n"] for t in h.T.values()), "bytes")
