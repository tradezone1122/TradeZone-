#!/usr/bin/env python3
"""VOID DYNAMIC EXECUTION ENGINE (+ PARALLEL THINKING): run a layer as a dependency graph.

Each node = one operation with explicit inputs; a node starts as soon as all its inputs exist (no fixed program order),
on a worker pool.  Records start / end of every node, so the same run gives:
  serial_s       : sum of node times (what a single in-order engine spends),
  critical_path_s: longest dependency chain of measured node times (lower bound for unlimited parallel engines),
  wall_s         : real time on this machine with `workers` threads.
The graph never changes WHAT is computed, only WHEN, so outputs are identical to the in-order execution.
"""
import concurrent.futures as cf
import threading
import time


class Graph:
    def __init__(self):
        self.nodes = {}                     # name -> (fn, deps)

    def add(self, name, fn, *deps):
        assert name not in self.nodes and all(d in self.nodes for d in deps), name
        self.nodes[name] = (fn, deps)
        return name


def run(g, workers=2):
    """execute; returns (values, timing) ; fn receives the dependency values in order"""
    vals, t = {}, {}
    left = {n: set(d) for n, (_, d) in g.nodes.items()}
    users = {n: [m for m, (_, d) in g.nodes.items() if n in d] for n in g.nodes}
    lock = threading.Lock()
    done = threading.Event()
    t0 = time.perf_counter()
    ex = cf.ThreadPoolExecutor(max(1, workers))
    err = []

    def start(n):
        fn, deps = g.nodes[n]

        def job():
            a = time.perf_counter()
            try:
                v = fn(*[vals[d] for d in deps])
            except BaseException as e:  # noqa: BLE001
                err.append(e)
                done.set()
                return
            b = time.perf_counter()
            ready = []
            with lock:
                vals[n] = v
                t[n] = (a - t0, b - t0)
                for u in users[n]:
                    left[u].discard(n)
                    if not left[u]:
                        ready.append(u)
                if len(vals) == len(g.nodes):
                    done.set()
            for u in ready:
                start(u)
        ex.submit(job)

    roots = [n for n, d in left.items() if not d]
    for n in roots:
        start(n)
    done.wait()
    ex.shutdown(wait=True)
    if err:
        raise err[0]
    wall = time.perf_counter() - t0
    dur = {n: b - a for n, (a, b) in t.items()}
    cp = {}
    for n in topo(g):
        cp[n] = dur[n] + max((cp[d] for d in g.nodes[n][1]), default=0.0)
    return vals, dict(wall_s=wall, serial_s=sum(dur.values()), critical_path_s=max(cp.values()), node_s=dur)


def topo(g):
    out, seen = [], set()

    def visit(n):
        if n in seen:
            return
        for d in g.nodes[n][1]:
            visit(d)
        seen.add(n)
        out.append(n)
    for n in g.nodes:
        visit(n)
    return out
