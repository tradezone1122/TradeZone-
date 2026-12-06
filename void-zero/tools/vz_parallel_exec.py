#!/usr/bin/env python3
"""VOID MASSIVE PARALLEL — real execution of Kimi routed experts by N logical workers on P physical workers.

Connected to the real executor: `KimiReal.par = ParallelExperts(n_logical, n_physical)` makes `ffn` compute every
routed expert through this engine instead of three whole-matrix calls.  Placement is weight-stationary: logical worker
j always owns the same row shard j of w1, w3 and w2 of every expert (rtl/vz_ep_dispatch-style dispatch by shard, not by
whole expert — the whole-expert placement idles 46-95 % of units on real routes, results/kimi_k31/parallel_sim.json).
Two dependency stages per expert chunk, as the simulator's moe.experts.w1w3 / moe.experts.w2:
  stage A  worker j: h[:, rows_j] = situ(w1[rows_j] x, w3[rows_j] x)          (x multicast to every worker)
  gather   h (all rows) -> every worker holding a w2 shard
  stage B  worker j: y[:, out_rows_j] = w2[out_rows_j] h
Each output row is the same dot product as in the whole-matrix call, and the canonical expert reduction order of
`ffn` is unchanged, so results are bit-identical (tested).  Logical workers are mapped onto P physical workers (threads
here; VOID engines later) round-robin: workers on one physical worker run one after the other and exchange no data.
Statistics per stage: wall, busy per logical worker, busy per physical worker, idle, imbalance, and the activation
bytes that would cross the interconnect between physical workers.  Label: CPU (this container) — the time is a CPU
measurement, not an engine measurement.

VOID ADAPTIVE COMPUTE (directive f): sched="dynamic" keeps the weight-stationary logical ownership (logical worker j
still owns shard j) but maps logical workers to physical workers at run time: physical workers pull the next logical
worker from one queue ordered by estimated work (rows x tokens, largest first).  A congested or slow physical worker
simply pulls fewer; the per-shard results and the reduction order are unchanged, so outputs stay bit-identical.  The
interconnect bytes are computed from the ACTUAL logical -> physical assignment of each stage.  `phys_delay` (seconds
added per logical task on given physical workers) injects congestion for tests and the A/B measurement only.
"""
import threading
import concurrent.futures as cf
import time

import numpy as np


def shards(M, n, gran=16):
    """row ranges for n logical workers; granule = 16 rows (QMV lane pass) or fewer rows when M < 16 n"""
    g = max(1, min(gran, M // n)) if n else M
    ng = max(1, M // g)
    edges = [round(i * M / ng) for i in range(ng + 1)]
    out = [[] for _ in range(n)]
    for i in range(ng):                                 # granule i -> worker i mod n (fixed: weight-stationary)
        out[i % n].append((edges[i], edges[i + 1]))
    return out


class ParallelExperts:
    def __init__(self, n_logical=16, n_physical=4, gran=16, sched="static", phys_delay=None):
        assert sched in ("static", "dynamic")
        self.n, self.P, self.gran, self.sched = int(n_logical), int(n_physical), gran, sched
        self.phys_delay = dict(phys_delay or {})
        self.pool = cf.ThreadPoolExecutor(self.P, thread_name_prefix="vz-par")
        self.stats = []
        self._mx = {}

    def _stage(self, jobs, work=None):
        """jobs[j] = list of callables for logical worker j.  static: physical p runs j = p, p + P, ...;
        dynamic: physical workers pull logical workers from one queue (largest estimated work first).
        Returns (wall, busy per logical worker, physical worker of each logical worker, busy per physical worker)."""
        busy = np.zeros(self.n)
        owner = np.full(self.n, -1, int)
        pbusy = np.zeros(self.P)
        if self.sched == "dynamic":
            w = work if work is not None else [len(j) for j in jobs]
            queue = sorted((j for j in range(self.n) if jobs[j]), key=lambda j: (-w[j], j))
        lock, nxt = threading.Lock(), [0]

        def run(p, j):
            t = time.perf_counter()
            for f in jobs[j]:
                f()
                if p in self.phys_delay:
                    time.sleep(self.phys_delay[p])
            dt = time.perf_counter() - t
            busy[j] += dt
            pbusy[p] += dt
            owner[j] = p

        def phys(p):
            if self.sched == "static":
                for j in range(p, self.n, self.P):
                    run(p, j)
                return
            while True:
                with lock:
                    if nxt[0] >= len(queue):
                        return
                    j = queue[nxt[0]]
                    nxt[0] += 1
                run(p, j)

        t0 = time.perf_counter()
        list(self.pool.map(phys, range(self.P)))
        return time.perf_counter() - t0, busy, owner, pbusy

    def experts(self, MX, situ, items):
        """items: list of (expert, xs [n_tok][K], w1p, w1s, w3p, w3s, w2p, w2s) -> {expert: y [n_tok][M2]}"""
        n = self.n
        hbuf, ybuf, plan = {}, {}, {}
        for e, xs, w1p, w1s, w3p, w3s, w2p, w2s in items:
            M1, M2 = w1p.shape[0], w2p.shape[0]
            plan[e] = (shards(M1, n, self.gran), shards(M2, n, self.gran))
            hbuf[e] = np.empty((xs.shape[0], M1), np.float32)
            ybuf[e] = np.empty((xs.shape[0], M2), np.float32)
        jobs = [[] for _ in range(n)]
        for e, xs, w1p, w1s, w3p, w3s, w2p, w2s in items:
            for j, rr in enumerate(plan[e][0]):
                for a, b in rr:
                    def f(e=e, xs=xs, a=a, b=b, w1p=w1p, w1s=w1s, w3p=w3p, w3s=w3s):
                        hbuf[e][:, a:b] = situ(MX(w1p[a:b], w1s[a:b])(xs), MX(w3p[a:b], w3s[a:b])(xs))
                    jobs[j].append(f)
        wkA = [sum((b - a) for e in plan for a, b in plan[e][0][j]) for j in range(n)]
        wa, ba, oa, pa = self._stage(jobs, wkA)
        jobs = [[] for _ in range(n)]
        for e, xs, w1p, w1s, w3p, w3s, w2p, w2s in items:
            for j, rr in enumerate(plan[e][1]):
                for a, b in rr:
                    def f(e=e, a=a, b=b, w2p=w2p, w2s=w2s):
                        ybuf[e][:, a:b] = MX(w2p[a:b], w2s[a:b])(hbuf[e])
                    jobs[j].append(f)
        wkB = [sum((b - a) for e in plan for a, b in plan[e][1][j]) for j in range(n)]
        wb, bb, ob, pb = self._stage(jobs, wkB)
        # interconnect bytes between PHYSICAL workers (logical workers on one physical worker share memory)
        Pn = min(self.P, n)
        noc = 0
        for e, xs, *_ in items:
            nt = xs.shape[0]
            used_a = len({int(oa[j]) for j, rr in enumerate(plan[e][0]) if rr})       # actual physical owners
            used_b = len({int(ob[j]) for j, rr in enumerate(plan[e][1]) if rr})
            noc += xs.nbytes * max(0, used_a - 1)                       # x multicast to stage-A holders
            noc += hbuf[e].nbytes * max(0, used_b - 1)                  # h all-gather to stage-B holders
            noc += ybuf[e].nbytes * (Pn - 1) // Pn                     # y rows back to the reducer
        st = dict(experts=len(items), logical=n, physical=self.P, wall_A=wa, wall_B=wb,
                  busy_logical=float(ba.sum() + bb.sum()),
                  max_logical_A=float(ba.max()), mean_logical_A=float(ba.mean()),
                  max_logical_B=float(bb.max()), mean_logical_B=float(bb.mean()), noc_bytes=int(noc),
                  max_phys=float(pa.max() + pb.max()), mean_phys=float(pa.mean() + pb.mean()),
                  tasks=sum(len(r) for p in plan.values() for r in p[0]) + sum(len(r) for p in plan.values() for r in p[1]))
        self.stats.append(st)
        return ybuf

    def summary(self):
        if not self.stats:
            return {}
        s = self.stats
        wall = sum(x["wall_A"] + x["wall_B"] for x in s)
        busy = sum(x["busy_logical"] for x in s)
        imb = (sum(x["max_logical_A"] + x["max_logical_B"] for x in s) /
               max(1e-12, sum(x["mean_logical_A"] + x["mean_logical_B"] for x in s)))
        pimb = sum(x["max_phys"] for x in s) / max(1e-12, sum(x["mean_phys"] for x in s))
        return dict(logical=self.n, physical=self.P, sched=self.sched, calls=len(s), wall_s=round(wall, 4),
                    busy_s=round(busy, 4), physical_imbalance=round(pimb, 3),
                    physical_utilisation=round(busy / max(1e-12, wall * self.P), 3), logical_imbalance=round(imb, 3),
                    noc_MB=round(sum(x["noc_bytes"] for x in s) / 1e6, 3), tasks=sum(x["tasks"] for x in s))
