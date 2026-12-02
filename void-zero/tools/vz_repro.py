#!/usr/bin/env python3
"""VOID ZERO — reproducibility helpers (phase 14): benchmark manifest + statistics.

    import vz_repro
    man = vz_repro.manifest(models=[...], datasets=[...], extra={...})
    st = vz_repro.stats([..])               # median, mean, stdev, min, max, n
    vz_repro.compare(a_runs, b_runs)        # is the difference larger than the run-to-run spread?

The manifest records everything needed to rerun a benchmark and to judge it: machine (CPU model, cores, RAM, kernel,
virtualisation), compiler and flags (from the Makefile), OpenMP/thread settings, cgroup memory limit, git commit and
dirty state, Python and library versions, sha256 of every model and dataset file (cached by path+size+mtime), and the
cache policy (this project never drops the system page cache without explicit approval).
"""
import hashlib
import json
import os
import platform
import statistics as S
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.expanduser("~/.cache/void-zero/sha256.json")


def _sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20, cwd=ROOT).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def sha256(path):
    st = os.stat(path)
    key = f"{os.path.realpath(path)}|{st.st_size}|{st.st_mtime_ns}"
    try:
        cache = json.load(open(CACHE))
    except (OSError, ValueError):
        cache = {}
    if key in cache:
        return cache[key]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    cache[key] = h.hexdigest()
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    json.dump(cache, open(CACHE, "w"))
    return cache[key]


def machine():
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    mem = next((int(l.split()[1]) // 1024 for l in open("/proc/meminfo") if l.startswith("MemTotal")), None)
    flags = next((l.split(":", 1)[1].split() for l in open("/proc/cpuinfo") if l.startswith("flags")), [])
    cg = None
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        if os.path.exists(p):
            cg = open(p).read().strip()
            break
    return dict(cpu=cpu, logical_cpus=os.cpu_count(), ram_mb=mem, kernel=platform.release(),
                hypervisor=_sh(["sh", "-c", "lscpu | grep -i '^Hypervisor vendor' | cut -d: -f2"]).strip() or None,
                amx_int8="amx_int8" in flags,
                avx512_vnni="avx512_vnni" in flags, cgroup_memory_limit=cg)


def build():
    mk = open(os.path.join(ROOT, "Makefile")).read()
    cflags = next((l.split("?=", 1)[1].strip() for l in mk.splitlines() if l.startswith("CFLAGS")), None)
    return dict(cc=_sh(["gcc", "--version"]).splitlines()[0] if _sh(["gcc", "--version"]) else None, cflags=cflags,
                libvoidzero_sha256=sha256(os.path.join(ROOT, "build", "libvoidzero.so"))
                if os.path.exists(os.path.join(ROOT, "build", "libvoidzero.so")) else None)


def manifest(models=(), datasets=(), extra=None):
    import numpy
    git = dict(commit=_sh(["git", "rev-parse", "HEAD"]), dirty=bool(_sh(["git", "status", "--porcelain"])))
    env = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OMP_WAIT_POLICY", "VZ_EXPERT_PAR", "VZ_RT_PAR_T") if k in os.environ}
    return dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), machine=machine(), build=build(), git=git, env=env,
                python=platform.python_version(), numpy=numpy.__version__,
                files={p: dict(size=os.path.getsize(p), sha256=sha256(p)) for p in list(models) + list(datasets)},
                cache_policy="system page cache NOT dropped; model weights warm in RAM unless stated", extra=extra or {})


def stats(xs):
    xs = [float(x) for x in xs]
    if not xs:
        return None
    return dict(n=len(xs), median=S.median(xs), mean=S.mean(xs), stdev=S.stdev(xs) if len(xs) > 1 else 0.0,
                min=min(xs), max=max(xs), cv=(S.stdev(xs) / S.mean(xs)) if len(xs) > 1 and S.mean(xs) else 0.0)


def compare(a, b):
    """difference of medians, and whether it is larger than the spread: 'distinct' only if the ranges do not overlap
    (conservative; with n >= 5 non-overlapping ranges is a strong signal), else 'within noise'"""
    sa, sb = stats(a), stats(b)
    rel = (sb["median"] - sa["median"]) / sa["median"]
    distinct = sb["min"] > sa["max"] or sb["max"] < sa["min"]
    return dict(median_a=sa["median"], median_b=sb["median"], rel_change=rel, ranges_overlap=not distinct,
                verdict="distinct" if distinct else "within noise")
