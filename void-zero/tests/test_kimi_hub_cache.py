#!/usr/bin/env python3
"""External-SSD mirror of the Kimi K3.1 streamer (tools/vz_kimi_hub.py mirror / local reads) — offline test with a fake
two-shard repository (no network): resumable download after an interruption, exact size check, SHA-256 check (a wrong
hub hash is rejected and the file kept as .part.bad), free-space guard (refuses before writing), reads served from the
complete local shard (no network call) and from the network when the shard is not mirrored, partial (.part) shards never
used for reads, a size-mismatched existing shard is reported and left untouched."""
import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
from collections import namedtuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_kimi_hub as H  # noqa: E402


def fake_shard(n_bytes, seed):
    hdr = {"t%d" % seed: {"dtype": "U8", "shape": [n_bytes], "data_offsets": [0, n_bytes]}}
    hb = json.dumps(hdr).encode()
    body = bytes((i * 7 + seed) & 255 for i in range(n_bytes))
    return struct.pack("<Q", len(hb)) + hb + body, hdr, len(hb)


class TestHubCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="kimicache_")
        self.meta = os.path.join(self.tmp, "meta")
        self.cache = os.path.join(self.tmp, "ssd")
        os.makedirs(os.path.join(self.meta, "hdr"))
        self.files = {}
        for i, nb in ((1, 5000), (2, 3333)):
            data, hdr, L = fake_shard(nb, i)
            n = H.shard_name(i)
            self.files[n] = data
            hdr["__header_len__"] = L
            json.dump(hdr, open(os.path.join(self.meta, "hdr", n + ".json"), "w"))
        self.net_calls = 0
        self.fail_after = None

    def fetch(self, name, a, b):
        self.net_calls += 1
        if self.fail_after is not None:
            if self.fail_after == 0:
                raise IOError("simulated disconnect")
            self.fail_after -= 1
        return self.files[name][a:b + 1]

    def sha(self, name):
        return hashlib.sha256(self.files[name]).hexdigest()

    def test_resume_verify_and_local_reads(self):
        n1 = H.shard_name(1)
        self.assertEqual(H.shard_size(n1, self.meta), len(self.files[n1]))
        self.fail_after = 2                                     # disconnect after 2 chunks
        with self.assertRaises(IOError):
            H.mirror([1], cache=self.cache, meta=self.meta, reserve=0, chunk=1000, fetch=self.fetch, sha_fn=self.sha,
                     log=lambda *_: None)
        part = os.path.join(self.cache, H.REV, n1 + ".part")
        self.assertEqual(os.path.getsize(part), 2000)
        self.assertIsNone(H.local_shard(n1, self.cache))       # a partial shard is never used for reads
        self.fail_after = None
        calls0 = self.net_calls
        r = H.mirror([1, 2], cache=self.cache, meta=self.meta, reserve=0, chunk=1000, fetch=self.fetch, sha_fn=self.sha,
                     log=lambda *_: None)
        self.assertEqual(r[0]["resumed_from"], 2000)
        s1, s2 = (len(self.files[H.shard_name(i)]) for i in (1, 2))
        self.assertEqual(self.net_calls - calls0, -(-(s1 - 2000) // 1000) + -(-s2 // 1000))   # only the missing chunks
        for n in self.files:
            self.assertEqual(open(os.path.join(self.cache, H.REV, n), "rb").read(), self.files[n])
        self.assertEqual(r[0]["verified"], "sha256")
        # second run: nothing downloaded
        calls1 = self.net_calls
        r2 = H.mirror([1, 2], cache=self.cache, meta=self.meta, reserve=0, fetch=self.fetch, sha_fn=self.sha,
                      log=lambda *_: None)
        self.assertEqual([x["status"] for x in r2], ["present", "present"])
        self.assertEqual(self.net_calls, calls1)
        # reads come from the SSD copy, not the network
        old_cache, old_net = H.CACHE, H._http_range_net
        H.CACHE = self.cache
        H._http_range_net = lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used"))
        try:
            self.assertEqual(H.http_range(n1, 100, 199), self.files[n1][100:200])
        finally:
            H.CACHE, H._http_range_net = old_cache, old_net

    def test_bad_hash_rejected(self):
        with self.assertRaises(IOError):
            H.mirror([2], cache=self.cache, meta=self.meta, reserve=0, chunk=1000, fetch=self.fetch,
                     sha_fn=lambda n: "0" * 64, log=lambda *_: None)
        d = os.path.join(self.cache, H.REV)
        self.assertTrue(os.path.exists(os.path.join(d, H.shard_name(2) + ".part.bad")))
        self.assertFalse(os.path.exists(os.path.join(d, H.shard_name(2))))

    def test_free_space_guard(self):
        DU = namedtuple("DU", "total used free")
        old = H.shutil.disk_usage
        H.shutil.disk_usage = lambda p: DU(10 ** 6, 10 ** 6 - 4000, 4000)
        try:
            with self.assertRaises(OSError):
                H.mirror([1], cache=self.cache, meta=self.meta, reserve=0, fetch=self.fetch, sha_fn=None,
                         log=lambda *_: None)
        finally:
            H.shutil.disk_usage = old
        self.assertEqual(self.net_calls, 0)
        self.assertFalse(os.path.exists(os.path.join(self.cache, H.REV, H.shard_name(1) + ".part")) and
                         os.path.getsize(os.path.join(self.cache, H.REV, H.shard_name(1) + ".part")) > 0)

    def test_size_mismatch_reported_untouched(self):
        d = os.path.join(self.cache, H.REV)
        os.makedirs(d)
        p = os.path.join(d, H.shard_name(1))
        open(p, "wb").write(b"x" * 10)
        with self.assertRaises(IOError):
            H.mirror([1], cache=self.cache, meta=self.meta, reserve=0, fetch=self.fetch, sha_fn=None, log=lambda *_: None)
        self.assertEqual(open(p, "rb").read(), b"x" * 10)

    def test_network_when_not_mirrored(self):
        old_cache, old_net = H.CACHE, H._http_range_net
        H.CACHE = self.cache
        H._http_range_net = lambda name, a, b, tries=6: self.fetch(name, a, b)
        try:
            self.assertEqual(H.http_range(H.shard_name(2), 0, 9), self.files[H.shard_name(2)][:10])
            self.assertEqual(self.net_calls, 1)
        finally:
            H.CACHE, H._http_range_net = old_cache, old_net


if __name__ == "__main__":
    unittest.main()
