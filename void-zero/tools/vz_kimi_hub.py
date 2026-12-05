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

External-SSD mirror (for a machine with enough local storage, e.g. a 5 TB external SSD): `mirror` copies shards of the
pinned revision to VZ_KIMI_CACHE/<rev>/ with resumable range downloads (<shard>.part grows; an interrupted copy resumes
from its length), a free-space guard (never fills the disk: it stops before a shard that does not fit with the reserve),
an exact size check against the safetensors header and a SHA-256 check against the hub's LFS hash when the hub reports
one (else "size-verified"). Every read then comes from a COMPLETE local shard when one exists (no re-download), and from
the network otherwise. Nothing about the SSD's speed is assumed here.
    VZ_KIMI_CACHE=/media/ssd/kimi python3 tools/vz_kimi_hub.py mirror [first-last]
"""
import concurrent.futures as cf
import shutil
import hashlib
import json
import os
import struct
import threading
import time
import urllib.error
import urllib.request

import numpy as np

REPO = "moonshotai/Kimi-K3.1-Pro"
REV = "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
NSHARD = 96
CHUNK = 32 << 20
META = os.environ.get("VZ_KIMI_META", "/home/user/models/kimi_meta")
CACHE = os.environ.get("VZ_KIMI_CACHE")          # optional local (SSD) mirror root
LOCAL = dict(reads=0, bytes=0)
_LOCAL_LOCK = threading.Lock()


def shard_name(i):
    return f"model-{i:05d}-of-{NSHARD:06d}.safetensors"


def url(name, rev=REV):
    return f"https://huggingface.co/{REPO}/resolve/{rev}/{name}"


def local_shard(name, cache=None, rev=REV):
    """path of a COMPLETE mirrored shard, or None"""
    cache = cache if cache is not None else CACHE
    if not cache:
        return None
    p = os.path.join(cache, rev, name)
    return p if os.path.isfile(p) else None


def http_range(name, a, b, tries=6):
    """bytes [a, b] (inclusive) of a repository file: from the local mirror when the shard is there, else the network"""
    p = local_shard(name)
    if p is not None:
        with open(p, "rb") as f:
            d = os.pread(f.fileno(), b - a + 1, a)
        if len(d) != b - a + 1:
            raise IOError(f"short local read {len(d)} != {b - a + 1} ({p})")
        with _LOCAL_LOCK:
            LOCAL["reads"] += 1
            LOCAL["bytes"] += len(d)
        return d
    return _http_range_net(name, a, b, tries)


def _http_range_net(name, a, b, tries=6):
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


def shard_size(name, meta=META):
    """exact file size of a shard from its safetensors header (8 + header length + end of the last tensor)"""
    h = json.load(open(os.path.join(meta, "hdr", name + ".json")))
    L = h.pop("__header_len__")
    h.pop("__metadata__", None)
    return 8 + L + max(v["data_offsets"][1] for v in h.values())


def remote_sha256(name, rev=REV):
    """the hub's LFS SHA-256 of a file (HEAD, x-linked-etag), or None when not reported"""
    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None                       # the hash is on the hub's own (redirect) response, not the CDN's
    try:
        r = urllib.request.Request(url(name, rev), method="HEAD")
        with urllib.request.build_opener(_NoRedirect).open(r, timeout=60) as f:
            e = f.headers.get("x-linked-etag") or ""
    except urllib.error.HTTPError as err:
        e = err.headers.get("x-linked-etag") or ""
    except Exception:  # noqa: BLE001 - optional check
        return None
    e = e.strip('"')
    return e if len(e) == 64 and all(c in "0123456789abcdef" for c in e) else None


def mirror(shards, cache=None, meta=META, reserve=20 << 30, chunk=256 << 20, fetch=None, sha_fn=remote_sha256,
           log=print):
    """copy shards (1-based indices) to <cache>/<rev>/ — resumable, free-space guarded, verified. Returns a list of
    per-shard records; raises before a shard that would not fit (keeping `reserve` bytes free)."""
    cache = cache if cache is not None else CACHE
    if not cache:
        raise ValueError("no cache directory (VZ_KIMI_CACHE)")
    fetch = fetch or _http_range_net
    d = os.path.join(cache, REV)
    os.makedirs(d, exist_ok=True)
    state_p = os.path.join(d, "mirror_state.json")
    state = json.load(open(state_p)) if os.path.exists(state_p) else {}
    out = []
    for i in shards:
        n = shard_name(i)
        size = shard_size(n, meta)
        final, part = os.path.join(d, n), os.path.join(d, n + ".part")
        if os.path.isfile(final):
            if os.path.getsize(final) != size:
                raise IOError(f"{final}: size {os.path.getsize(final)} != header {size} (not touched; inspect it)")
            out.append(dict(shard=n, status="present", bytes=size, sha256=state.get(n, {}).get("sha256")))
            continue
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > size:
            raise IOError(f"{part}: {have} bytes > expected {size} (not touched; inspect it)")
        free = shutil.disk_usage(d).free
        if free - (size - have) < reserve:
            raise OSError(f"not enough space for {n}: needs {size - have} B + reserve {reserve} B, free {free} B")
        t0 = time.time()
        with open(part, "ab") as f:
            a = have
            while a < size:
                b = min(size, a + chunk) - 1
                blk = fetch(n, a, b)
                if len(blk) != b - a + 1:
                    raise IOError(f"{n}: short read at {a}")
                f.write(blk)
                f.flush()
                os.fsync(f.fileno())
                a = b + 1
        if os.path.getsize(part) != size:
            raise IOError(f"{part}: size after download != header")
        h = hashlib.sha256()
        with open(part, "rb") as f:
            for blk in iter(lambda: f.read(64 << 20), b""):
                h.update(blk)
        got = h.hexdigest()
        want = sha_fn(n) if sha_fn else None
        if want is not None and want != got:
            os.replace(part, part + ".bad")
            raise IOError(f"{n}: SHA-256 {got} != hub {want} (kept as .part.bad)")
        os.replace(part, final)
        state[n] = dict(sha256=got, verified="sha256" if want else "size", bytes=size, resumed_from=have,
                        seconds=round(time.time() - t0, 1))
        with open(state_p + ".tmp", "w") as f:
            json.dump(state, f, indent=1)
        os.replace(state_p + ".tmp", state_p)
        out.append(dict(shard=n, status="downloaded", **state[n]))
        log(out[-1])
    return out


class PriorityPool:
    """VOID MEMORY SCHEDULER (I/O side): N worker threads serving the LOWEST priority value first (FIFO within a
    priority).  Demand reads (priority 0, e.g. routed experts on the critical path) overtake queued prefetch reads
    (priority 1, e.g. the next layer's dense weights); a request already in flight is never interrupted."""

    def __init__(self, n):
        import heapq
        self._h, self._hp, self._seq = [], heapq, 0
        self._cv = threading.Condition()
        for i in range(n):
            threading.Thread(target=self._run, name=f"vz-io-{i}", daemon=True).start()

    def submit(self, prio, fn, *args):
        f = cf.Future()
        with self._cv:
            self._hp.heappush(self._h, (prio, self._seq, f, fn, args))
            self._seq += 1
            self._cv.notify()
        return f

    def _run(self):
        while True:
            with self._cv:
                while not self._h:
                    self._cv.wait()
                _, _, f, fn, args = self._hp.heappop(self._h)
            if not f.set_running_or_notify_cancel():
                continue
            try:
                f.set_result(fn(*args))
            except BaseException as e:  # noqa: BLE001 - delivered to the waiting caller
                f.set_exception(e)


def coalesce_runs(spans, max_gap=0):
    """spans: [(shard, off, n, key)] -> [(shard, a, b_exclusive, [(key, off, n)])]: byte ranges of the same shard that
    touch (or are at most max_gap bytes apart) merged into one sequential run; gap bytes are read and discarded."""
    runs = []
    for sh, off, n, key in sorted(spans, key=lambda x: (x[0], x[1])):
        if runs and runs[-1][0] == sh and off - runs[-1][2] <= max_gap and off >= runs[-1][1]:
            r = runs[-1]
            runs[-1] = (sh, r[1], max(r[2], off + n), r[3] + [(key, off, n)])
        else:
            runs.append((sh, off, off + n, [(key, off, n)]))
    return runs


class KimiHub:
    def __init__(self, meta=META, threads=16, coalesce=False, priority=False, max_gap=0):
        # coalesce: tensors adjacent in a shard are read as ONE sequential run (e.g. an expert's six MXFP4 tensors are
        # one 17.5 MB span) -> far fewer requests / IOs; priority: demand reads overtake dense-prefetch reads
        # (requests issued from the dense-prefetch thread get priority 1).  Bytes delivered are identical either way.
        self.meta, self.threads = meta, threads
        self.coalesce, self.priority, self.max_gap = bool(coalesce), bool(priority), int(max_gap)
        self.ppool = PriorityPool(threads) if (coalesce or priority) else None
        self.requests = 0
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
        self.bg = cf.ThreadPoolExecutor(1, thread_name_prefix="vz-dense-prefetch")

    def info(self, name):
        return self.T[name]

    def has(self, name):
        return name in self.T

    def _parts(self, name, lo=0, hi=None):
        t = self.T[name]
        hi = t["n"] if hi is None else hi
        return [(t["shard"], t["off"] + a, t["off"] + min(hi, a + CHUNK) - 1) for a in range(lo, hi, CHUNK)]

    def _raw_many_coalesced(self, names):
        prio = 1 if (self.priority and threading.current_thread().name.startswith("vz-dense-prefetch")) else 0
        runs = coalesce_runs([(self.T[n]["shard"], self.T[n]["off"], self.T[n]["n"], n) for n in names],
                             self.max_gap if self.coalesce else -1)
        jobs = []
        for sh, a, b, members in runs:
            fs = [self.ppool.submit(prio, http_range, sh, x, min(b, x + CHUNK) - 1) for x in range(a, b, CHUNK)]
            jobs.append((a, members, fs))
        with self.lock:
            self.requests += sum(len(fs) for _, _, fs in jobs)
        out = {}
        for a, members, fs in jobs:
            buf = b"".join(f.result() for f in fs)
            for n, off, ln in members:
                out[n] = buf[off - a: off - a + ln]
        return out

    def raw_many(self, names):
        """{name: bytes} for whole tensors, all ranges in parallel"""
        t0 = time.time()
        if self.ppool is not None:
            pre = self._raw_many_coalesced(list(dict.fromkeys(names)))
            jobs = {n: None for n in names}
        else:
            pre = None
            jobs = {n: [self.pool.submit(http_range, *p) for p in self._parts(n)] for n in names}
            with self.lock:
                self.requests += sum(len(v) for v in jobs.values())
        out = {}
        for n, fs in jobs.items():
            d = pre[n] if pre is not None else b"".join(f.result() for f in fs)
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
        return dict(bytes=self.bytes, reads=self.reads, requests=self.requests, seconds=round(self.seconds, 1),
                    MBps=round(self.bytes / max(self.seconds, 1e-9) / 1e6, 1), local_reads=LOCAL["reads"],
                    local_bytes=LOCAL["bytes"], cache=CACHE)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "mirror":
        lo, hi = (int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else f"1-{NSHARD}").split("-"))
        fetch_headers()
        mirror(range(lo, hi + 1))
        sys.exit(0)
    fetch_headers()
    h = KimiHub()
    print(len(h.T), "tensors", sum(t["n"] for t in h.T.values()), "bytes")
