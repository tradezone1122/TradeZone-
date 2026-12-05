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
"""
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
    def __init__(self, n_logical=16, n_physical=4, gran=16):
        self.n, self.P, self.gran = int(n_logical), int(n_physical), gran
        self.pool = cf.ThreadPoolExecutor(self.P, thread_name_prefix="vz-par")
        self.stats = []
        self._mx = {}

    def _stage(self, jobs):
        """jobs[j] = list of callables for logical worker j; physical p runs workers j = p, p + P, ..."""
        busy = np.zeros(self.n)

        def phys(p):
            for j in range(p, self.n, self.P):
                t = time.perf_counter()
                for f in jobs[j]:
                    f()
                busy[j] += time.perf_counter() - t

        t0 = time.perf_counter()
        list(self.pool.map(phys, range(self.P)))
        return time.perf_counter() - t0, busy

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
        wa, ba = self._stage(jobs)
        jobs = [[] for _ in range(n)]
        for e, xs, w1p, w1s, w3p, w3s, w2p, w2s in items:
            for j, rr in enumerate(plan[e][1]):
                for a, b in rr:
                    def f(e=e, a=a, b=b, w2p=w2p, w2s=w2s):
                        ybuf[e][:, a:b] = MX(w2p[a:b], w2s[a:b])(hbuf[e])
                    jobs[j].append(f)
        wb, bb = self._stage(jobs)
        # interconnect bytes between PHYSICAL workers (logical workers on one physical worker share memory)
        Pn = min(self.P, n)
        noc = 0
        for e, xs, *_ in items:
            nt = xs.shape[0]
            used_a = len({j % self.P for j, rr in enumerate(plan[e][0]) if rr})
            used_b = len({j % self.P for j, rr in enumerate(plan[e][1]) if rr})
            noc += xs.nbytes * max(0, used_a - 1)                       # x multicast to stage-A holders
            noc += hbuf[e].nbytes * max(0, used_b - 1)                  # h all-gather to stage-B holders
            noc += ybuf[e].nbytes * (Pn - 1) // Pn                     # y rows back to the reducer
        st = dict(experts=len(items), logical=n, physical=self.P, wall_A=wa, wall_B=wb,
                  busy_logical=float(ba.sum() + bb.sum()),
                  max_logical_A=float(ba.max()), mean_logical_A=float(ba.mean()),
                  max_logical_B=float(bb.max()), mean_logical_B=float(bb.mean()), noc_bytes=int(noc),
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
        return dict(logical=self.n, physical=self.P, calls=len(s), wall_s=round(wall, 4), busy_s=round(busy, 4),
                    physical_utilisation=round(busy / max(1e-12, wall * self.P), 3), logical_imbalance=round(imb, 3),
                    noc_MB=round(sum(x["noc_bytes"] for x in s) / 1e6, 3), tasks=sum(x["tasks"] for x in s))
