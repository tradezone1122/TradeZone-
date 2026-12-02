#!/usr/bin/env python3
"""VOID ZERO — external storage support (phase 10C): run projects directly from an external SSD.

    python3 tools/vz_external.py detect                         # external/removable volumes, filesystem, capacity
    python3 tools/vz_external.py index /media/ssd               # find projects and model files (read-only)
    python3 tools/vz_external.py verify /media/ssd/x.vzm        # fingerprint + full per-tensor checksum check

Design rules:
  * the external volume is READ-ONLY for VOID ZERO: files are opened O_RDONLY (the engine uses O_RDONLY and
    O_RDONLY|O_DIRECT), nothing is written, renamed or deleted there; the index lives on the internal disk under
    ~/.cache/void-zero/volumes/<volume id>.json (a few KB);
  * the SSD is storage, not memory: execution uses the existing residency planner / streaming engine with a RAM
    budget; only the bytes the plan needs are read (partial loading, random access to expert blocks, sequential
    streaming of dense layers);
  * three DIFFERENT identity/integrity levels (never confused):
      meta     : size + mtime + BLAKE2b of the VZM header/tensor table/JSON (or first 1 MiB) — catches replaced files,
                 truncation, rewritten headers; does NOT read the weights;
      sampled  : meta + BLAKE2b of 64 blocks of 4 KiB at fixed positions spread over the whole file — catches many
                 weight edits cheaply, but a change outside the sampled blocks (with size and mtime restored) is missed;
      full     : `verify` — every tensor's checksum (reads the whole file): the only complete content check;
    on reconnection the fingerprint (default: sampled) must match before anything is executed;
  * disconnection: an I/O error during a step is reported by the engine (retries first); ResilientSession then
    checks whether the file is still reachable, waits for the volume to come back (same fingerprint), reopens the
    model and replays the token history to rebuild the KV cache, so generation resumes with identical results.
"""
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODEL_EXT = {".vzm": "vzm", ".gguf": "gguf", ".safetensors": "safetensors", ".void": "void-lang", ".vzx": "vzx"}
PROJECT_MARKERS = ("config.json", "tokenizer.json")
INDEX_DIR = os.path.expanduser("~/.cache/void-zero/volumes")


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def detect(include_internal=False):
    """block devices with a mounted filesystem; `external` = USB/Thunderbolt/removable/hot-pluggable (as reported
    by the kernel). Capacity and free space come from statvfs of the mount point."""
    lb = json.loads(_run(["lsblk", "-J", "-b", "-o", "NAME,PATH,TYPE,TRAN,RM,HOTPLUG,SIZE,MODEL,SERIAL,MOUNTPOINT,ROTA,PKNAME"]) or "{}")
    flat = []

    def walk(xs, parent=None):
        for x in xs:
            x["_parent"] = parent
            flat.append(x)
            walk(x.get("children", []), x)
    walk(lb.get("blockdevices", []))
    out = []
    for x in flat:
        mp = x.get("mountpoint")
        if not mp:
            continue
        top = x
        while top.get("_parent"):
            top = top["_parent"]
        tran = top.get("tran") or x.get("tran")
        external = bool(tran in ("usb", "thunderbolt", "ieee1394") or top.get("rm") or top.get("hotplug"))
        if not external and not include_internal:
            continue
        fs = _run(["findmnt", "-no", "FSTYPE,UUID,LABEL", mp]).split()
        st = os.statvfs(mp)
        out.append(dict(device=x.get("path"), disk=top.get("path"), model=(top.get("model") or "").strip(),
                        serial=top.get("serial"), transport=tran, removable=bool(top.get("rm")), hotplug=bool(top.get("hotplug")),
                        rotational=bool(top.get("rota")), external=external, mountpoint=mp, fstype=fs[0] if fs else None,
                        capacity_bytes=st.f_blocks * st.f_frsize, free_bytes=st.f_bavail * st.f_frsize,
                        size_bytes=int(x.get("size") or 0)))
    return out


def volume_id(mountpoint):
    st = os.statvfs(mountpoint)
    uuid = _run(["findmnt", "-no", "UUID", mountpoint]).strip()
    return uuid or f"fsid-{st.f_fsid:x}"


SAMPLE_BLOCKS, SAMPLE_SIZE = 64, 4096


def sample_offsets(size):
    """64 fixed positions spread uniformly over the file (first and last block included)"""
    if size <= SAMPLE_SIZE:
        return [0]
    n = SAMPLE_BLOCKS
    return sorted({int(i * (size - SAMPLE_SIZE) / (n - 1)) for i in range(n)})


def fingerprint(path, level="sampled"):
    """identity of a model file. level 'meta': stat + BLAKE2b of the VZM header/table/JSON (or first 1 MiB);
    'sampled': meta + BLAKE2b of 64 fixed 4 KiB blocks across the file. Neither is a full content check (see verify)."""
    st = os.stat(path)
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        head = f.read(4096)
        if head[:4] == b"VZM1" or path.endswith(".vzm"):
            import vz_import
            v = struct.unpack_from(vz_import.HDR_FMT, head)
            table_end, json_len = v[3], v[4]
            f.seek(0)
            h.update(f.read(table_end + json_len))
        else:
            f.seek(0)
            h.update(f.read(1 << 20))
        fp = dict(path=os.path.realpath(path), dev=st.st_dev, ino=st.st_ino, size=st.st_size, mtime_ns=st.st_mtime_ns,
                  head_hash=h.hexdigest(), level=level)
        if level == "sampled":
            hs = hashlib.blake2b(digest_size=16)
            for off in sample_offsets(st.st_size):
                f.seek(off)
                hs.update(f.read(SAMPLE_SIZE))
            fp["sample_hash"] = hs.hexdigest()
    return fp


def same_file(fp_a, fp_b):
    """same identity at the weaker of the two levels (device numbers may change when a USB disk is re-plugged and
    are not compared). A metadata change alone (mtime) is treated as a different file: conservative."""
    keys = ["size", "mtime_ns", "head_hash"]
    if fp_a.get("sample_hash") and fp_b.get("sample_hash"):
        keys.append("sample_hash")
    return all(fp_a[k] == fp_b[k] for k in keys)


def describe_model(path, kind):
    info = {}
    try:
        if kind == "vzm":
            import vz_import
            meta, ents = vz_import.read_vzm(path)
            info = dict(arch=meta.get("arch"), weight_type=meta.get("weight_type"), tensors=len(ents),
                        weight_bytes=sum(e["nbytes"] for e in ents))
        elif kind == "gguf":
            with open(path, "rb") as f:
                info = dict(magic_ok=f.read(4) == b"GGUF")
    except Exception as e:                                  # noqa: BLE001
        info = dict(error=str(e)[:200])
    return info


def index(root, save=True, max_files=200000, fingerprint_level="meta"):
    """walk the volume READ-ONLY; record projects (dirs with model files or config/tokenizer) and model files"""
    root = os.path.realpath(root)
    t0 = time.time()
    files, projects, seen, dirs, truncated = [], {}, 0, 0, False
    for dirpath, dirnames, filenames in os.walk(root, onerror=lambda e: None):
        dirs += 1
        dirnames[:] = [d for d in dirnames if not d.startswith((".", "$", "System Volume Information"))]
        if seen >= max_files:                       # limit reached: stop the whole traversal, not one directory
            truncated = True
            dirnames[:] = []
            break
        for fn in filenames:
            if seen >= max_files:
                truncated = True
                break
            seen += 1
            ext = os.path.splitext(fn)[1].lower()
            if ext in MODEL_EXT:
                p = os.path.join(dirpath, fn)
                kind = MODEL_EXT[ext]
                ent = dict(kind=kind, fingerprint=fingerprint(p, fingerprint_level), **describe_model(p, kind))
                files.append(ent)
                projects.setdefault(dirpath, []).append(fn)
        if any(m in filenames for m in PROJECT_MARKERS):
            projects.setdefault(dirpath, [])
    vol = volume_id(root) if os.path.ismount(root) else f"dir-{hashlib.blake2b(root.encode(), digest_size=6).hexdigest()}"
    idx = dict(volume=vol, root=root, indexed_at=time.strftime("%Y-%m-%dT%H:%M:%S"), seconds=time.time() - t0,
               files_seen=seen, dirs_visited=dirs, truncated=truncated, max_files=max_files, models=files, projects=[dict(path=k, model_files=v) for k, v in sorted(projects.items())])
    if save:
        os.makedirs(INDEX_DIR, exist_ok=True)
        idx["index_file"] = os.path.join(INDEX_DIR, vol + ".json")
        with open(idx["index_file"], "w") as f:
            json.dump(idx, f, indent=1)
    return idx


def verify(path):
    """full integrity check of a VZM file: every tensor checksum (the engine's own verify)"""
    import vz_lib
    m = vz_lib.Model(path, mode=vz_lib.MODE_STREAM, max_seq=8, lazy=True)
    try:
        bad = m.verify()
    finally:
        m.close()
    return dict(fingerprint=fingerprint(path), bad_tensors=bad)


class Disconnected(RuntimeError):
    pass


class ResilientSession:
    """A model run from external storage that survives disconnection.

    open() fingerprints the file and opens the engine in stream mode with a residency plan (RAM budget), and the
    VOID runtime on top of it (program `vzx`) or the engine directly. step() runs tokens; on an I/O error it checks
    whether the file is still reachable: if not -> Disconnected. resume() waits for the file to come back, refuses
    a changed file (fingerprint), reopens and replays the token history (prefill) so the KV state is rebuilt."""

    def __init__(self, path, plan, vzx=None, max_seq=512, max_t=128):
        self.path, self.plan, self.vzx, self.max_seq, self.max_t = path, plan, vzx, max_seq, max_t
        self.history, self.events = [], []
        self.fp = fingerprint(path)
        self.m = self.rt = None
        self._open()

    def _open(self):
        import vz_lib
        self.m = vz_lib.Model(self.path, mode=vz_lib.MODE_STREAM, max_seq=self.max_seq, lazy=True)
        L = self.m.h.n_layers
        dense, slots = self.plan
        self.m.set_plan([1 if i < dense else 0 for i in range(L)], [slots] * L if self.m.h.n_experts else None, True)
        self.m.preload()
        if self.vzx:
            self.rt = vz_lib.Runtime(self.vzx, self.m, max_t=self.max_t, max_seq=self.max_seq)

    def close(self):
        if self.rt:
            self.rt.close()
        if self.m:
            self.m.close()
        self.m = self.rt = None

    def _fwd(self, tokens, pos):
        if self.rt:
            return self.rt.run(tokens, pos=pos)[0]
        return self.m.forward(tokens, pos)

    def step(self, tokens):
        pos = len(self.history)
        try:
            out = self._fwd(tokens, pos)
        except RuntimeError as e:
            reachable, readable = self.probe()
            self.events.append(dict(t=time.time(), event="io_error", reachable=reachable, readable=readable, error=str(e)[:200]))
            # classification by probing the file itself, not by parsing the message: gone or unreadable = disconnected
            if not reachable or not readable:
                raise Disconnected(str(e))
            raise
        self.history += list(tokens)
        return out

    def probe(self):
        """(path exists, its first and last 4 KiB can be read with O_DIRECT, i.e. from the device, not the cache)"""
        if not os.path.exists(self.path):
            return False, False
        try:
            fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_DIRECT", 0))
            try:
                import mmap
                buf = mmap.mmap(-1, 4096)
                size = os.fstat(fd).st_size
                for off in (0, max(0, (size - 4096) // 4096 * 4096)):
                    os.preadv(fd, [buf], off)
                return True, True
            finally:
                os.close(fd)
        except OSError:
            return True, False

    def resume(self, timeout_s=60.0, poll_s=0.2):
        t0 = time.time()
        self.close()
        while time.time() - t0 < timeout_s:
            if os.path.exists(self.path):
                try:
                    fp = fingerprint(self.path)
                except OSError:
                    fp = None
                if fp is not None:
                    if not same_file(fp, self.fp):
                        self.events.append(dict(t=time.time(), event="refused_changed_file", fingerprint=fp))
                        raise RuntimeError("the model file changed while disconnected: refused (fingerprint mismatch)")
                    try:
                        self._open()
                        hist, self.history = self.history, []
                        out = None
                        for i in range(0, len(hist), self.max_t):     # replay: rebuilds the KV cache
                            out = self.step(hist[i:i + self.max_t])
                        self.events.append(dict(t=time.time(), event="resumed", waited_s=time.time() - t0, replayed=len(hist)))
                        return out
                    except RuntimeError:
                        self.close()
            time.sleep(poll_s)
        self.events.append(dict(t=time.time(), event="resume_timeout"))
        raise Disconnected(f"{self.path} did not come back within {timeout_s} s")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect")
    d.add_argument("--all", action="store_true", help="include internal disks")
    i = sub.add_parser("index")
    i.add_argument("root")
    v = sub.add_parser("verify")
    v.add_argument("path")
    a = ap.parse_args()
    if a.cmd == "detect":
        r = detect(a.all)
        print(json.dumps(r, indent=1) if r else "no external volume detected")
    elif a.cmd == "index":
        r = index(a.root)
        print(json.dumps({k: v for k, v in r.items() if k != "models"}, indent=1))
        for mo in r["models"]:
            print(mo["kind"], mo["fingerprint"]["path"], mo["fingerprint"]["size"], mo.get("arch", ""))
    else:
        print(json.dumps(verify(a.path), indent=1))


if __name__ == "__main__":
    main()
