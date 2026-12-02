#!/usr/bin/env python3
"""Phase 8.1 step 1: storage benchmark safety. Uses DUMMY files only (never user data or real models).

Proves: pre-existing files (including ones with the exact names the old tools used, and a fake .vzm model)
keep identical content, inode, size and mtime through dry runs, full runs, failures, SIGTERM and SIGKILL;
the tools delete nothing they did not create; dry run writes nothing; unsafe targets are refused.

    python3 tests/test_storage_safety.py
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
sys.path.insert(0, TOOLS)
import vz_safe_io as S  # noqa: E402

PY = sys.executable
# The tests write <= 64 MiB into a temp directory. They state the free-space margin explicitly so that the
# file-safety checks do not depend on how full the host disk is; the default policy (max(1 GiB, 5 %)) is
# tested separately in TestFreeSpacePolicy.
MARGIN = ["--free-margin-mb", "512"]
BENCH = os.path.join(TOOLS, "vz_storage_bench.py")
SUITE = os.path.join(TOOLS, "vz_hw_suite.py")
# names the phase-8 tools wrote to / deleted in the target directory
DANGEROUS_NAMES = ["vz_bench.dat", "olmoe-q4.vzm", "test.dat", "model.vzm", ".vz_manifest.json"]


def snapshot(d):
    """identity + content of every entry under d (recursive)"""
    out = {}
    for root, dirs, files in os.walk(d):
        for n in dirs + files:
            p = os.path.join(root, n)
            out[os.path.relpath(p, d)] = S.file_sig(p)
    return out


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="vz_safety_")
        self.addCleanup(shutil.rmtree, self.dir, True)
        for n in DANGEROUS_NAMES:                    # "user" files with the names the old tools used
            with open(os.path.join(self.dir, n), "wb") as f:
                f.write(os.urandom(4096) + n.encode())
        os.mkdir(os.path.join(self.dir, "user_models"))
        with open(os.path.join(self.dir, "user_models", "my-model.vzm"), "wb") as f:
            f.write(b"VZM1" + os.urandom(64 << 10))  # fake model
        os.symlink(os.path.join(self.dir, "user_models", "my-model.vzm"), os.path.join(self.dir, "link.vzm"))
        self.before = snapshot(self.dir)

    def assertUntouched(self):
        after = snapshot(self.dir)
        for k, v in self.before.items():
            self.assertIn(k, after, f"user file {k} was deleted")
            self.assertEqual(after[k], v, f"user file {k} changed")
        extra = [k for k in after if k not in self.before]
        return extra

    def bench(self, *extra, check=True):
        out = os.path.join(self.dir + "_out", f"r{time.time_ns()}.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        self.addCleanup(shutil.rmtree, os.path.dirname(out), True)
        p = subprocess.run([PY, BENCH, "--target-dir", self.dir, "--label", "dummy", "--kind", "test", "--size-mb", "16",
                            "--tiny", "--thermal-seconds", "0", "--allow-rootfs", *MARGIN, "--out", out, *extra],
                           capture_output=True, text=True, timeout=300)
        if check:
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        return p, out


class TestStorageBenchSafety(Base):
    def test_full_run_leaves_user_files_and_no_residue(self):
        p, out = self.bench()
        self.assertEqual(self.assertUntouched(), [], "workspace not removed after a normal run")
        r = json.load(open(out))
        self.assertFalse(r["system_page_cache_dropped"])
        self.assertTrue(r["workspace"].startswith(os.path.join(os.path.realpath(self.dir), S.PREFIX)))

    def test_dry_run_writes_nothing(self):
        p, out = self.bench("--dry-run")
        self.assertEqual(self.assertUntouched(), [])
        self.assertFalse(os.path.exists(out))
        plan = json.loads(p.stdout)
        self.assertTrue(plan["dry_run"])
        self.assertTrue(any("O_EXCL" in o for o in plan["operations"]))

    def test_old_path_option_refused(self):
        p, _ = self.bench("--path", os.path.join(self.dir, "vz_bench.dat"), check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("no longer accepted", p.stderr)
        self.assertEqual(self.assertUntouched(), [])

    def test_results_never_overwritten(self):
        out = os.path.join(self.dir, "vz_bench.dat")      # an existing user file as --out
        p = subprocess.run([PY, BENCH, "--target-dir", self.dir, "--label", "x", "--kind", "t", "--size-mb", "16", "--tiny",
                            "--thermal-seconds", "0", "--allow-rootfs", *MARGIN, "--out", out], capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(self.assertUntouched(), [])

    def test_insufficient_space_refused_before_writing(self):
        p, _ = self.bench("--size-mb", str(1 << 30), check=False)    # 1 PiB
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("not enough free space", p.stderr)
        self.assertEqual(self.assertUntouched(), [])

    def test_sigterm_cleans_up(self):
        out = os.path.join(self.dir + "_o2.json")
        self.addCleanup(lambda: os.path.exists(out) and os.remove(out))
        p = subprocess.Popen([PY, BENCH, "--target-dir", self.dir, "--label", "x", "--kind", "t", "--size-mb", "64",
                              "--thermal-seconds", "60", "--allow-rootfs", *MARGIN, "--out", out], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE)
        self._wait_workspace_file()
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=120)
        self.assertEqual(self.assertUntouched(), [], "SIGTERM left files behind")

    def test_sigkill_then_cleanup_stale(self):
        out = os.path.join(self.dir + "_o3.json")
        self.addCleanup(lambda: os.path.exists(out) and os.remove(out))
        p = subprocess.Popen([PY, BENCH, "--target-dir", self.dir, "--label", "x", "--kind", "t", "--size-mb", "64",
                              "--thermal-seconds", "60", "--allow-rootfs", *MARGIN, "--out", out], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE)
        ws = self._wait_workspace_file()
        p.kill()
        p.wait()
        self.assertTrue(os.path.isdir(ws), "after SIGKILL the workspace is expected to remain")
        # a user drops a file into the stale workspace: cleanup must keep it (and the directory)
        with open(os.path.join(ws, "user_note.txt"), "w") as f:
            f.write("mine")
        rep = S.cleanup_stale(self.dir)
        self.assertTrue(os.path.isfile(os.path.join(ws, "user_note.txt")))
        self.assertFalse(os.path.exists(os.path.join(ws, "test.dat")), "tool's own file not removed")
        self.assertEqual(sorted(os.listdir(ws)), [S.MANIFEST, "user_note.txt"])
        self.assertUntouched()
        self.assertTrue(rep)

    def _wait_workspace_file(self):
        t0 = time.time()
        while time.time() - t0 < 60:
            for d in os.listdir(self.dir):
                if d.startswith(S.PREFIX) and os.path.exists(os.path.join(self.dir, d, "test.dat")):
                    return os.path.join(self.dir, d)
            time.sleep(0.05)
        self.fail("benchmark did not start")


class TestSafeWorkspace(Base):
    def test_create_never_overwrites(self):
        with S.SafeWorkspace(self.dir, allow_rootfs=True, log=lambda s: None) as ws:
            with ws.create("a.dat") as f:
                f.write(b"1")
            with self.assertRaises(FileExistsError):
                ws.create("a.dat")
            for bad in ("../vz_bench.dat", "/etc/passwd", "..", S.MANIFEST, "sub/x"):
                with self.assertRaises(S.SafetyError):
                    ws.create(bad)
        self.assertEqual(self.assertUntouched(), [])

    def test_symlink_planted_in_workspace_not_followed(self):
        with S.SafeWorkspace(self.dir, allow_rootfs=True, log=lambda s: None) as ws:
            target = os.path.join(self.dir, "user_models", "my-model.vzm")
            os.symlink(target, os.path.join(ws.path, "evil.dat"))
            with self.assertRaises(FileExistsError):
                ws.create("evil.dat")                     # O_EXCL|O_NOFOLLOW
            os.unlink(os.path.join(ws.path, "evil.dat"))
        self.assertEqual(self.assertUntouched(), [])

    def test_replaced_file_not_deleted(self):
        ws = S.SafeWorkspace(self.dir, allow_rootfs=True, log=lambda s: None)
        with ws.create("a.dat") as f:
            f.write(b"tool data")
        ws.finish("a.dat")
        # someone replaces the tool's file with their own (different inode) — must survive cleanup
        os.unlink(ws.file("a.dat"))
        with open(ws.file("a.dat"), "w") as f:
            f.write("user data")
        r = ws.cleanup()
        self.assertTrue(os.path.isfile(os.path.join(ws.path, "a.dat")))
        self.assertEqual(open(os.path.join(ws.path, "a.dat")).read(), "user data")
        self.assertIn("a.dat", [k for k, _ in r["kept"]])
        shutil.rmtree(ws.path)
        self.assertUntouched()

    def test_tampered_manifest_cannot_delete_outside(self):
        ws = S.SafeWorkspace(self.dir, allow_rootfs=True, log=lambda s: None)
        with ws.create("a.dat") as f:
            f.write(b"x")
        st = os.stat(os.path.join(self.dir, "vz_bench.dat"))
        m = json.load(open(os.path.join(ws.path, S.MANIFEST)))
        m["files"]["../vz_bench.dat"] = dict(dev=st.st_dev, ino=st.st_ino, size=st.st_size)
        m["pid"] = 999999999
        json.dump(m, open(os.path.join(ws.path, S.MANIFEST), "w"))
        S._unregister(ws)
        ws.closed = True
        S.cleanup_stale(self.dir)
        self.assertEqual(self.assertUntouched(), [])

    def test_copy_in_verified_and_source_untouched(self):
        src = os.path.join(self.dir, "user_models", "my-model.vzm")
        with S.SafeWorkspace(self.dir, allow_rootfs=True, log=lambda s: None) as ws:
            dst = ws.copy_in(src, "model.vzm")
            self.assertEqual(open(dst, "rb").read(), open(src, "rb").read())
        self.assertEqual(self.assertUntouched(), [])

    def test_dry_run_workspace(self):
        ws = S.SafeWorkspace(self.dir, dry_run=True, allow_rootfs=True, log=lambda s: None)
        self.assertIsNone(ws.create("a.dat"))
        ws.copy_in(os.path.join(self.dir, "user_models", "my-model.vzm"), "m.vzm")
        ws.cleanup()
        self.assertGreaterEqual(len(ws.ops), 4)
        self.assertEqual(self.assertUntouched(), [])

    def test_unsafe_targets_refused(self):
        for t in ("/", "/etc", "/proc", "/sys", os.path.join(self.dir, "vz_bench.dat"), os.path.join(self.dir, "nope")):
            with self.assertRaises(S.SafetyError, msg=t):
                S.validate_target(t, allow_rootfs=True)
        with self.assertRaises(S.SafetyError):
            S.validate_target(self.dir)                       # root filesystem without --allow-rootfs
        with self.assertRaises(S.SafetyError):
            S.validate_target(self.dir, allow_rootfs=True, expect_mount="/mnt/definitely-not-this")

    def test_drop_caches_needs_explicit_permission(self):
        r = S.drop_system_caches()
        self.assertFalse(r["done"])
        self.assertIn("not allowed", r["reason"])


class TestHwSuiteSafety(Base):
    def suite(self, *extra):
        res = self.dir + "_results"
        self.addCleanup(shutil.rmtree, res, True)
        return subprocess.run([PY, SUITE, self.dir, "dummy", "test", "--allow-rootfs", *MARGIN, "--size-mb", "16", "--storage-tiny",
                               "--thermal-seconds", "0", "--model", os.path.join(self.dir, "user_models", "my-model.vzm"),
                               "--results-root", res, *extra], capture_output=True, text=True, timeout=600), res

    def test_default_is_dry_run(self):
        p, res = self.suite("--budgets", "768")
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        self.assertIn("DRY RUN", p.stderr)
        plan = json.loads(p.stdout[: p.stdout.rindex("}") + 1])
        self.assertTrue(plan["dry_run"])
        self.assertFalse(plan["allow_drop_caches"])
        self.assertFalse(os.path.exists(res))
        self.assertEqual(self.assertUntouched(), [])

    def test_execute_requires_matching_confirmation(self):
        for extra in ([], ["--confirm-target", "/tmp"]):
            p, res = self.suite("--execute", "--skip-engine", *extra)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("--confirm-target", p.stderr)
        self.assertEqual(self.assertUntouched(), [])

    def test_execute_storage_only(self):
        p, res = self.suite("--execute", "--confirm-target", self.dir, "--skip-engine")
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        runs = os.listdir(res)
        self.assertEqual(len(runs), 1)
        self.assertTrue(os.path.isfile(os.path.join(res, runs[0], "storage.json")))
        self.assertEqual(self.assertUntouched(), [])


class TestFreeSpacePolicy(Base):
    """the default margin is unchanged (max(1 GiB, 5 %)); an explicit margin cannot go below 256 MiB"""

    def test_default_margin_policy(self):
        self.assertEqual(S.default_margin(10 * S.GiB), S.GiB)
        self.assertEqual(S.default_margin(1000 * S.GiB), 50 * S.GiB)

    def test_default_margin_applied_without_option(self):
        ws = S.SafeWorkspace(self.dir, dry_run=True, allow_rootfs=True, log=lambda s: None)
        total, free = shutil.disk_usage(self.dir).total, shutil.disk_usage(self.dir).free
        need_ok = free - S.default_margin(total) - (64 << 20)
        if need_ok > 0:
            ws.check_space(need_ok)
            self.assertEqual(ws.info["free_margin_bytes"], S.default_margin(total))
        with self.assertRaises(S.SafetyError):                          # 1 MiB more than the policy allows
            ws.check_space(free - S.default_margin(total) + (1 << 20))
        ws.cleanup()
        self.assertEqual(self.assertUntouched(), [])

    def test_explicit_margin_below_minimum_refused(self):
        p, _ = self.bench("--free-margin-mb", "16", check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("below the minimum", p.stderr)
        self.assertEqual(self.assertUntouched(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
