#!/usr/bin/env python3
"""VOID ZERO — safe file operations for benchmarks that write to storage devices (phase 8.1, step 1).

Every benchmark that writes to a device goes through a SafeWorkspace:

  * the target must be an existing, writable DIRECTORY on a mounted filesystem (resolved with realpath,
    symlinks followed once, the mount point and device recorded); "/" and system directories are refused;
  * a NEW private directory  <target>/vz_bench_<host>_<pid>_<random>/  is created with mkdir (fails if it
    exists) — nothing outside it is ever created, written, truncated or deleted;
  * every file is created with O_CREAT|O_EXCL|O_NOFOLLOW (never overwrites, never follows a symlink) and
    recorded in a manifest (<workspace>/.vz_manifest.json: name, device, inode, size) BEFORE data is written;
  * cleanup deletes only manifest entries that are still the same file (same device + inode, regular file,
    directly inside the workspace, and — once written — same size and BLAKE2b of the first 64 KiB, because
    filesystems reuse inode numbers); anything else found there is left untouched, and the workspace
    directory is removed only if it is then empty (os.rmdir, never a recursive delete);
  * free space is checked before writing (need + max(1 GiB, 5 % of the filesystem); an operator may state an
    explicit margin with --free-margin-mb, never below 256 MiB);
  * cleanup runs on normal exit, exceptions, SIGINT/SIGTERM/SIGHUP (atexit + signal handlers); after a
    SIGKILL or power loss, `cleanup_stale(target)` removes the workspaces whose owner process is gone,
    under the same rules;
  * dry run: every operation is logged ("would create ...") and nothing is written;
  * page cache: the only cache operation done by default is posix_fadvise(DONTNEED) on the workspace's
    own files. /proc/sys/vm/drop_caches (drops the WHOLE system's clean page cache, dentries and inodes,
    slowing every other program until it refills; needs root) is written only by drop_system_caches(),
    which refuses unless the caller passes allow=True (the CLI flag --allow-drop-caches).
"""
import hashlib
import json
import os
import secrets
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time

GiB = 1 << 30
MiB = 1 << 20
MIN_MARGIN = 256 * MiB          # an explicit --free-margin-mb can never go below this


def default_margin(total_bytes):
    """free-space policy kept on the filesystem after a write: max(1 GiB, 5 % of its size)"""
    return max(GiB, int(0.05 * total_bytes))

MANIFEST = ".vz_manifest.json"
PREFIX = "vz_bench_"
REFUSED_DIRS = {"/", "/bin", "/boot", "/dev", "/etc", "/lib", "/lib64", "/proc", "/root", "/run", "/sbin", "/sys",
                "/usr", "/var"}


class SafetyError(RuntimeError):
    pass


def mount_of(path):
    """(mount point, source device, fstype) of the filesystem holding path"""
    try:
        out = subprocess.run(["findmnt", "-no", "TARGET,SOURCE,FSTYPE", "-T", path], capture_output=True, text=True,
                             timeout=10).stdout.split()
        if len(out) >= 3:
            return out[0], out[1], out[2]
    except (OSError, subprocess.SubprocessError):
        pass
    p = os.path.realpath(path)
    while not os.path.ismount(p):
        p = os.path.dirname(p)
    return p, "?", "?"


def validate_target(target, *, allow_rootfs=False, expect_mount=None):
    """resolve and check a benchmark target directory; returns a dict describing it, or raises SafetyError"""
    if not target:
        raise SafetyError("no target directory given")
    real = os.path.realpath(target)
    if not os.path.exists(real):
        raise SafetyError(f"target {target!r} does not exist")
    if not os.path.isdir(real):
        raise SafetyError(f"target {target!r} is not a directory (give the directory, the tool picks its own file names)")
    if real in REFUSED_DIRS or any(real == d or real.startswith(d + "/") for d in ("/proc", "/sys", "/dev", "/boot", "/etc")):
        raise SafetyError(f"target {real!r} is a system directory: refused")
    if not os.access(real, os.W_OK | os.X_OK):
        raise SafetyError(f"target {real!r} is not writable")
    mnt, src, fstype = mount_of(real)
    if fstype in ("proc", "sysfs", "devtmpfs", "cgroup", "cgroup2", "squashfs", "overlay") and not allow_rootfs:
        raise SafetyError(f"target filesystem {fstype} on {mnt} is not a storage device under test")
    if mnt == "/" and not allow_rootfs:
        raise SafetyError(f"target {real!r} is on the root filesystem: pass --allow-rootfs to test the system disk")
    if expect_mount and os.path.realpath(expect_mount) != mnt:
        raise SafetyError(f"target {real!r} is on mount {mnt!r}, not on the expected {expect_mount!r}")
    return dict(target=real, mount=mnt, source=src, fstype=fstype)


def file_sig(path):
    """identity + content fingerprint used by the tests (and by the suite to prove the source model is untouched)"""
    st = os.stat(path, follow_symlinks=False)
    h = hashlib.blake2b(digest_size=16)
    if stat.S_ISREG(st.st_mode):
        with open(path, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
    return dict(dev=st.st_dev, ino=st.st_ino, size=st.st_size, mtime_ns=st.st_mtime_ns, mode=st.st_mode, hash=h.hexdigest())


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class SafeWorkspace:
    def __init__(self, target, *, dry_run=False, allow_rootfs=False, expect_mount=None, log=None):
        self.dry_run = dry_run
        self.info = validate_target(target, allow_rootfs=allow_rootfs, expect_mount=expect_mount)
        self.ops = []                       # every operation, executed or (dry run) planned
        self.log = log or (lambda s: print(s, file=sys.stderr))
        self.files = {}                     # name -> {dev, ino, size}
        self.closed = False
        name = f"{PREFIX}{socket.gethostname()[:20]}_{os.getpid()}_{secrets.token_hex(4)}"
        name = "".join(c if c.isalnum() or c in "_-" else "_" for c in name)
        self.path = os.path.join(self.info["target"], name)
        self._op(f"mkdir {self.path}")
        if not dry_run:
            os.mkdir(self.path, 0o700)       # FileExistsError if it exists: never reuse a directory
            self.dev = os.stat(self.path).st_dev
            self._save_manifest()
            _register(self)

    # ----------------------------------------------------------------------------------------------- helpers
    def _op(self, s):
        self.ops.append(s)
        if self.dry_run:
            self.log(f"[dry-run] would {s}")

    def _save_manifest(self):
        if self.dry_run:
            return
        m = dict(tool="void-zero safe workspace", pid=os.getpid(), host=socket.gethostname(),
                 created=time.strftime("%Y-%m-%dT%H:%M:%S"), workspace=self.path, files=self.files)
        tmp = os.path.join(self.path, MANIFEST + ".tmp")
        with open(tmp, "w") as f:
            json.dump(m, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, os.path.join(self.path, MANIFEST))   # both inside our own directory

    def _name_ok(self, name):
        if not name or "/" in name or name in (".", "..") or name.startswith(".vz_manifest"):
            raise SafetyError(f"invalid workspace file name {name!r}")

    def check_space(self, need_bytes, margin_bytes=None):
        """need + margin must be free. Default margin (the policy): max(1 GiB, 5 % of the filesystem).
        An explicit margin_bytes (operator option --free-margin-mb) may not go below MIN_MARGIN."""
        free = shutil.disk_usage(self.info["target"]).free
        total = shutil.disk_usage(self.info["target"]).total
        margin = default_margin(total) if margin_bytes is None else int(margin_bytes)
        if margin < MIN_MARGIN:
            raise SafetyError(f"free-space margin {margin / MiB:.0f} MiB below the minimum {MIN_MARGIN / MiB:.0f} MiB")
        self.info["free_margin_bytes"] = margin
        self._op(f"check free space: need {need_bytes / GiB:.2f} GiB + margin {margin / GiB:.2f} GiB, have {free / GiB:.2f} GiB")
        if free < need_bytes + margin:
            raise SafetyError(f"not enough free space on {self.info['mount']}: need {need_bytes / GiB:.2f} GiB "
                              f"+ {margin / GiB:.2f} GiB margin, have {free / GiB:.2f} GiB")
        return free

    # ----------------------------------------------------------------------------------------------- files
    def create(self, name, mode=0o600):
        """create a NEW file in the workspace; returns a writable binary file object (None in dry run)"""
        self._name_ok(name)
        p = os.path.join(self.path, name)
        self._op(f"create {p} (O_CREAT|O_EXCL|O_NOFOLLOW)")
        if self.dry_run:
            return None
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
        st = os.fstat(fd)
        self.files[name] = dict(dev=st.st_dev, ino=st.st_ino, size=0, finished=False)
        self._save_manifest()               # recorded before any data is written
        return os.fdopen(fd, "wb")

    def finish(self, name):
        """record the final size of a file once written"""
        if self.dry_run:
            return
        p = os.path.join(self.path, name)
        self.files[name].update(size=os.stat(p).st_size, head=_head_hash(p), finished=True)
        self._save_manifest()

    def file(self, name):
        self._name_ok(name)
        return os.path.join(self.path, name)

    def copy_in(self, src, name, chunk=16 << 20):
        """copy src (opened read-only) into a new workspace file; verifies size + BLAKE2b of the copy"""
        src = os.path.realpath(src)
        size = os.path.getsize(src)
        self._op(f"copy {src} -> {os.path.join(self.path, name)} ({size / GiB:.2f} GiB, source opened read-only)")
        if self.dry_run:
            return None
        h1, h2 = hashlib.blake2b(digest_size=16), hashlib.blake2b(digest_size=16)
        with open(src, "rb") as fi, self.create(name) as fo:
            for blk in iter(lambda: fi.read(chunk), b""):
                h1.update(blk)
                fo.write(blk)
            fo.flush()
            os.fsync(fo.fileno())
        self.finish(name)
        with open(self.file(name), "rb") as f:
            for blk in iter(lambda: f.read(chunk), b""):
                h2.update(blk)
        if h1.hexdigest() != h2.hexdigest() or os.path.getsize(self.file(name)) != size:
            raise SafetyError(f"copy of {src} does not match the source")
        return self.file(name)

    def drop_own_cache(self, name):
        """posix_fadvise(DONTNEED) on one of OUR files: evicts only that file's pages"""
        self._op(f"posix_fadvise DONTNEED {self.file(name)}")
        if self.dry_run:
            return False
        try:
            fd = os.open(self.file(name), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
            return True
        except OSError:
            return False

    # ----------------------------------------------------------------------------------------------- cleanup
    def cleanup(self):
        if self.closed:
            return dict(removed=[], kept=[])
        self.closed = True
        self._op(f"cleanup {self.path}: remove only files listed in the manifest with unchanged device/inode")
        if self.dry_run:
            return dict(removed=[], kept=[])
        r = _cleanup_dir(self.path, self.files)
        _unregister(self)
        return r

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.cleanup()
        return False


def _head_hash(p, n=64 << 10):
    with open(p, "rb") as f:
        return hashlib.blake2b(f.read(n), digest_size=16).hexdigest()


def _cleanup_dir(path, files):
    """delete manifest-listed files that are still the files we created; never anything else"""
    removed, kept = [], []
    dev = os.stat(path).st_dev
    for name, rec in files.items():
        if "/" in name or name in (".", ".."):
            kept.append((name, "invalid name in manifest"))
            continue
        p = os.path.join(path, name)
        try:
            st = os.stat(p, follow_symlinks=False)
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(st.st_mode) or st.st_dev != rec["dev"] or st.st_ino != rec["ino"] or st.st_dev != dev:
            kept.append((name, "not the file this tool created (type/device/inode changed)"))
            continue
        # inode numbers are reused after a delete: a finished file must also keep its size and first 64 KiB
        if rec.get("finished") and (st.st_size != rec.get("size") or _head_hash(p) != rec.get("head")):
            kept.append((name, "not the file this tool created (size/content changed)"))
            continue
        os.unlink(p)
        removed.append(name)
    for aux in (MANIFEST, MANIFEST + ".tmp"):
        p = os.path.join(path, aux)
        if os.path.isfile(p) and not os.path.islink(p):
            os.unlink(p)
    leftover = sorted(os.listdir(path))
    if leftover:
        kept += [(n, "not created by this tool: left in place") for n in leftover if n not in dict(kept)]
        # keep a manifest so a later cleanup_stale can still see what is ours (nothing of ours remains)
        with open(os.path.join(path, MANIFEST), "w") as f:
            json.dump(dict(tool="void-zero safe workspace", pid=-1, files={}, note="kept: contains foreign files"), f)
    else:
        os.rmdir(path)
    return dict(removed=removed, kept=kept)


def cleanup_stale(target, *, dry_run=False, log=None):
    """remove workspaces left by crashed runs (owner process gone) under the same rules as cleanup()"""
    log = log or (lambda s: print(s, file=sys.stderr))
    real = os.path.realpath(target)
    report = []
    for d in sorted(os.listdir(real)):
        p = os.path.join(real, d)
        if not d.startswith(PREFIX) or os.path.islink(p) or not os.path.isdir(p):
            continue
        mf = os.path.join(p, MANIFEST)
        try:
            with open(mf) as fh:
                m = json.load(fh)
        except (OSError, ValueError):
            report.append((d, "kept: no readable manifest (not ours or corrupted)"))
            continue
        if m.get("host") == socket.gethostname() and m.get("pid", -1) > 0 and _pid_alive(m["pid"]) and m["pid"] != os.getpid():
            report.append((d, f"kept: owner pid {m['pid']} still running"))
            continue
        if dry_run:
            log(f"[dry-run] would clean stale workspace {p}: {sorted(m.get('files', {}))}")
            report.append((d, "dry-run"))
            continue
        r = _cleanup_dir(p, m.get("files", {}))
        report.append((d, r))
    return report


def drop_system_caches(*, allow=False, dry_run=False):
    """write 3 to /proc/sys/vm/drop_caches — affects the whole system, so it needs an explicit allow=True"""
    if not allow:
        return dict(done=False, reason="not allowed: pass --allow-drop-caches to drop the system-wide page cache")
    if dry_run:
        return dict(done=False, reason="dry run")
    try:
        os.sync()
        with open("/proc/sys/vm/drop_caches", "w") as f:
            f.write("3\n")
        return dict(done=True)
    except OSError as e:
        return dict(done=False, reason=str(e))


# ------------------------------------------------------------------- crash / signal safety
_LIVE = []
_HANDLERS_INSTALLED = [False]


def _register(ws):
    _LIVE.append(ws)
    if not _HANDLERS_INSTALLED[0]:
        import atexit
        atexit.register(_cleanup_all)
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            prev = signal.getsignal(s)

            def h(signum, frame, prev=prev):
                _cleanup_all()
                if callable(prev) and prev not in (signal.SIG_IGN, signal.SIG_DFL):
                    prev(signum, frame)
                sys.exit(128 + signum)
            signal.signal(s, h)
        _HANDLERS_INSTALLED[0] = True


def _unregister(ws):
    if ws in _LIVE:
        _LIVE.remove(ws)


def _cleanup_all():
    for ws in list(_LIVE):
        try:
            ws.cleanup()
        except Exception as e:              # noqa: BLE001
            print(f"cleanup of {ws.path} failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="clean workspaces left by crashed VOID ZERO benchmarks")
    ap.add_argument("--cleanup-stale", required=True, metavar="TARGET_DIR")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for d, r in cleanup_stale(a.cleanup_stale, dry_run=a.dry_run):
        print(d, r)
