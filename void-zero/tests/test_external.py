#!/usr/bin/env python3
"""Phase 10C: external-storage software support, tested on a SIMULATED volume: an ext4 image on a loop device
mounted at a temporary mount point (this machine has no physical external SSD). The real 5 TB SSD acceptance
test is BLOCKED until such a device is attached; see docs/10C-external-ssd-report.md.

Disconnection is simulated by unmounting the volume (the path disappears) together with the engine's I/O fault
injection (reads fail with EIO-like errors, as when a USB device is pulled); reconnection by mounting it again.

    sudo python3 tests/test_external.py
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_external as X  # noqa: E402
import vz_lib  # noqa: E402
from voidc.voidc import compile_source  # noqa: E402

SRC = "/home/user/models/vzm/qwen2.5-0.5b-q4.vzm"
IDS = "/home/user/models/data/qwen_eval.npy"


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def can_mount():
    return os.geteuid() == 0 and shutil.which("losetup") and shutil.which("mkfs.ext4")


def tree_state(root):
    out = {}
    for dp, dn, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            st = os.stat(p)
            out[p] = (st.st_size, st.st_mtime_ns, hashlib.blake2b(open(p, "rb").read(1 << 20)).hexdigest())
    return out


@unittest.skipUnless(can_mount() and os.path.exists(SRC), "needs root, loop devices and the Qwen model")
class TestExternalStorage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.mkdtemp(prefix="vz_extsim_", dir="/home/user")
        cls.img = os.path.join(cls.work, "volume.img")
        cls.mnt = os.path.join(cls.work, "mnt")
        os.mkdir(cls.mnt)
        sh("truncate", "-s", "800M", cls.img)
        assert sh("mkfs.ext4", "-q", "-L", "VZEXTSIM", cls.img).returncode == 0
        cls.loop = sh("losetup", "-f", "--show", cls.img).stdout.strip()
        cls.mount()
        proj = os.path.join(cls.mnt, "projects", "qwen-demo")
        os.makedirs(proj)
        shutil.copyfile(SRC, os.path.join(proj, "model.vzm"))
        shutil.copyfile("/home/user/models/Qwen2.5-0.5B/config.json", os.path.join(proj, "config.json"))
        open(os.path.join(cls.mnt, "projects", "notes.txt"), "w").write("user data")
        os.sync()
        cls.model = os.path.join(proj, "model.vzm")
        cls.vzx = os.path.join(cls.work, "qwen2.vzx")                       # program on the internal disk
        compile_source(open(os.path.join(ROOT, "lang", "qwen2.void")).read(), cls.vzx, model_override=cls.model)
        cls.ids = np.load(IDS)[:60].tolist()
        r = vz_lib.Model(SRC, mode=vz_lib.MODE_RAM, max_seq=128)
        cls.ref = [r.forward(cls.ids[:32], 0)] + [r.forward([t], 32 + i) for i, t in enumerate(cls.ids[32:60])]
        r.close()

    @classmethod
    def mount(cls):
        assert sh("mount", "-o", "rw", cls.loop, cls.mnt).returncode == 0

    @classmethod
    def tearDownClass(cls):
        vz_lib.Model.inject_fault(1, 0)
        sh("umount", "-l", cls.mnt)
        sh("losetup", "-d", cls.loop)
        shutil.rmtree(cls.work, ignore_errors=True)

    def setUp(self):
        if not os.path.ismount(self.mnt):
            self.mount()

    def test_detect_reports_filesystem_and_capacity(self):
        vols = X.detect(include_internal=True)
        v = next((v for v in vols if v["mountpoint"] == self.mnt), None)
        self.assertIsNotNone(v)
        self.assertEqual(v["fstype"], "ext4")
        self.assertGreater(v["capacity_bytes"], 600 << 20)
        self.assertGreater(v["free_bytes"], 100 << 20)
        self.assertFalse(v["external"])          # honest: a loop device is not reported as external hardware

    def test_index_is_read_only_and_finds_projects(self):
        before = tree_state(self.mnt)
        idx = X.index(self.mnt)
        self.assertEqual(tree_state(self.mnt), before)             # nothing written on the volume
        self.assertTrue(idx["index_file"].startswith(X.INDEX_DIR))
        self.assertFalse(idx["index_file"].startswith(self.mnt))
        m = [x for x in idx["models"] if x["kind"] == "vzm"]
        self.assertEqual(len(m), 1)
        self.assertEqual(m[0]["arch"], "qwen2")
        self.assertIn(os.path.join(self.mnt, "projects", "qwen-demo"), [p["path"] for p in idx["projects"]])

    def test_execute_in_place_partial_loading(self):
        before = tree_state(self.mnt)
        free0 = shutil.disk_usage("/home/user").used
        s = X.ResilientSession(self.model, plan=(0, 0), vzx=self.vzx, max_seq=128)
        try:
            s.m.reset_stats()
            out = [s.step(self.ids[:32])] + [s.step([t]) for t in self.ids[32:44]]
            for a, b in zip(self.ref, out):
                self.assertTrue(np.array_equal(a, b))
            st = s.m.stats()
            self.assertGreater(st["bytes_read"], 0)                   # read directly from the volume
        finally:
            s.close()
        self.assertEqual(tree_state(self.mnt), before)
        self.assertLess(abs(shutil.disk_usage("/home/user").used - free0), 50 << 20)   # no copy on the internal disk

    def test_disconnect_and_resume_identical(self):
        s = X.ResilientSession(self.model, plan=(0, 0), vzx=self.vzx, max_seq=128)
        try:
            out = [s.step(self.ids[:32])] + [s.step([t]) for t in self.ids[32:40]]
            # pull the device: path disappears and reads fail
            self.assertEqual(sh("umount", "-l", self.mnt).returncode, 0)
            vz_lib.Model.inject_fault(1, 10 ** 6)
            with self.assertRaises(X.Disconnected):
                s.step([self.ids[40]])
            # plug it back in
            vz_lib.Model.inject_fault(1, 0)
            self.mount()
            s.resume(timeout_s=30)
            out += [s.step([t]) for t in self.ids[40:60]]
            for a, b in zip(self.ref, out):
                self.assertTrue(np.array_equal(a, b))
            ev = [e["event"] for e in s.events]
            self.assertEqual(ev, ["io_error", "resumed"])
            self.assertFalse(s.events[0]["reachable"])
        finally:
            vz_lib.Model.inject_fault(1, 0)
            s.close()

    def test_changed_file_refused_after_reconnection(self):
        p = os.path.join(self.mnt, "projects", "qwen-demo", "copy.vzm")
        shutil.copyfile(self.model, p)
        s = X.ResilientSession(p, plan=(0, 0), vzx=self.vzx, max_seq=128)
        try:
            s.step(self.ids[:16])
            s.close()
            with open(p, "r+b") as f:                                  # another tool rewrote the file meanwhile
                f.seek(5000)
                f.write(b"\x01\x02")
            with self.assertRaisesRegex(RuntimeError, "fingerprint"):
                s.resume(timeout_s=5)
        finally:
            s.close()
            os.remove(p)

    def test_verify_detects_corruption(self):
        p = os.path.join(self.mnt, "projects", "qwen-demo", "corrupt.vzm")
        shutil.copyfile(self.model, p)
        self.assertEqual(X.verify(p)["bad_tensors"], 0)
        with open(p, "r+b") as f:                                      # flip bytes inside the weights
            f.seek(os.path.getsize(p) // 2)
            b = f.read(16)
            f.seek(os.path.getsize(p) // 2)
            f.write(bytes(x ^ 0xFF for x in b))
        self.assertGreater(X.verify(p)["bad_tensors"], 0)
        os.remove(p)
        self.assertEqual(X.verify(self.model)["bad_tensors"], 0)      # the original is untouched

    # ------------------------------------------------------------------ phase 10E hardening
    def test_max_files_stops_whole_traversal(self):
        big = os.path.join(self.mnt, "many")
        for d in range(30):
            os.makedirs(os.path.join(big, f"d{d:02d}"), exist_ok=True)
            for f in range(100):
                open(os.path.join(big, f"d{d:02d}", f"f{f}.txt"), "w").close()
        try:
            before = tree_state(self.mnt)
            idx = X.index(self.mnt, save=False, max_files=250)
            self.assertTrue(idx["truncated"])
            self.assertEqual(idx["files_seen"], 250)
            self.assertLess(idx["dirs_visited"], 12)                # stopped, did not walk the other directories
            full = X.index(self.mnt, save=False)
            self.assertFalse(full["truncated"])
            self.assertGreater(full["files_seen"], 3000)
            self.assertEqual(tree_state(self.mnt), before)          # still read-only
        finally:
            shutil.rmtree(big)

    def copy_model(self, name):
        p = os.path.join(self.mnt, "projects", "qwen-demo", name)
        shutil.copyfile(self.model, p)
        self.addCleanup(lambda: os.path.exists(p) and os.remove(p))
        return p

    def test_fingerprint_levels_size_metadata_weights(self):
        p = self.copy_model("fp.vzm")
        base_meta, base_s = X.fingerprint(p, "meta"), X.fingerprint(p, "sampled")
        st = os.stat(p)
        # 1) metadata change only (mtime): treated as a different file (conservative)
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
        self.assertFalse(X.same_file(base_s, X.fingerprint(p)))
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
        self.assertTrue(X.same_file(base_s, X.fingerprint(p)))
        # 2) weight bytes changed INSIDE a sampled block, size and mtime restored: meta misses it, sampled catches it
        off = X.sample_offsets(st.st_size)[30] + 100
        with open(p, "r+b") as f:
            f.seek(off); b = f.read(1); f.seek(off); f.write(bytes([b[0] ^ 1]))
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
        self.assertTrue(X.same_file(base_meta, X.fingerprint(p, "meta")))
        self.assertFalse(X.same_file(base_s, X.fingerprint(p, "sampled")))
        with open(p, "r+b") as f:
            f.seek(off); f.write(b)
        # 3) weight bytes changed OUTSIDE every sampled block: sampled misses it, only the full verify catches it
        offs = X.sample_offsets(st.st_size)
        off2 = (offs[40] + offs[41]) // 2
        with open(p, "r+b") as f:
            f.seek(off2); b2 = f.read(1); f.seek(off2); f.write(bytes([b2[0] ^ 1]))
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
        self.assertTrue(X.same_file(base_s, X.fingerprint(p, "sampled")))
        self.assertGreater(X.verify(p)["bad_tensors"], 0)
        # 4) size change
        with open(p, "ab") as f:
            f.write(b"x")
        self.assertFalse(X.same_file(base_meta, X.fingerprint(p, "meta")))

    def test_interrupted_reads_are_retried(self):
        s = X.ResilientSession(self.model, plan=(0, 0), vzx=self.vzx, max_seq=128)
        try:
            vz_lib.Model.inject_fault(1, 2)                         # two failed reads in the middle of a step
            out = [s.step(self.ids[:32])] + [s.step([t]) for t in self.ids[32:40]]
            for a, b in zip(self.ref, out):
                self.assertTrue(np.array_equal(a, b))
            self.assertEqual(s.events, [])
        finally:
            vz_lib.Model.inject_fault(1, 0)
            s.close()

    def test_io_error_on_reachable_file_is_not_a_disconnection(self):
        s = X.ResilientSession(self.model, plan=(0, 0), vzx=self.vzx, max_seq=128)
        try:
            s.step(self.ids[:16])
            vz_lib.Model.inject_fault(1, 10 ** 6)
            with self.assertRaises(RuntimeError) as cm:
                s.step([self.ids[16]])
            self.assertNotIsInstance(cm.exception, X.Disconnected)  # the device answers: probe says readable
            self.assertTrue(s.events[-1]["reachable"] and s.events[-1]["readable"])
        finally:
            vz_lib.Model.inject_fault(1, 0)
            s.close()

    def test_unmount_and_remount_detected(self):
        self.assertIn(self.mnt, [v["mountpoint"] for v in X.detect(include_internal=True)])
        uuid = X.volume_id(self.mnt)
        self.assertEqual(sh("umount", self.mnt).returncode, 0)
        self.assertNotIn(self.mnt, [v["mountpoint"] for v in X.detect(include_internal=True)])
        self.mount()
        self.assertIn(self.mnt, [v["mountpoint"] for v in X.detect(include_internal=True)])
        self.assertEqual(X.volume_id(self.mnt), uuid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
