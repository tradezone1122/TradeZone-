#!/usr/bin/env python3
"""VOID MULTI-ENGINE — barrier-synchronous vs streaming (barrier-free) expert parallelism, discrete-event model (ARCH).

Idea source: StreamEP (SOSP'26 artifact; its StreamInfer code was NOT in the archive — only scripts and the README
describe it as barrier-free disaggregated attention / expert execution).  This is VOID's own model.

Workload: REAL Kimi K3.1 routes (results/kimi_k31/gen_paris_q8pack.router.npz: 92 MoE layers x 8 positions, 16 of 896
experts each).  A batch of B tokens per layer is drawn (with replacement, seeded) from that layer's real route rows.
Engines: N expert engines, experts placed round-robin by id (VOID EP placement); A attention engines.
Cost per (micro-batch, layer) on an expert engine: a x distinct experts it owns that are hit (weight read / setup) +
b x token-expert assignments it owns (compute).  Attention: c x tokens, split over the attention engines.
Interference: each task's time is multiplied by a lognormal factor (sigma) — models a congested link or busy engine.

  barrier : every layer is one global step: attention of the whole batch, then all expert engines, then a global
            barrier — layer time = attention + max over engines (stragglers stall everyone)
  stream  : the batch is split into M micro-batches that flow independently; each engine serves its FIFO queue as
            work arrives; a micro-batch enters layer l+1 attention when its layer-l expert parts are all done.
Output: makespan for all layers, per-engine utilisation.  Units are abstract time (ARCH, not hardware).
"""
import argparse, heapq, json
import numpy as np


def load_routes(path):
    z = np.load(path)
    by = {}
    for (l, _), r in zip(z["keys"], z["ids"]):
        by.setdefault(int(l), []).append(np.asarray(r, np.int64))
    return [np.stack(by[l]) for l in sorted(by)]


def expert_work(rows, N, a, b, seen=None, layer=None):
    """seen: set of (layer, expert) whose weights are already on their engine (resident-weight regime); a is then
    charged only the first time an engine needs that expert for that layer"""
    w = np.zeros(N)
    for e in np.unique(rows):
        if seen is not None:
            if (layer, int(e)) in seen:
                continue
            seen.add((layer, int(e)))
        w[e % N] += a
    np.add.at(w, rows.reshape(-1) % N, b)
    return w


def simulate(routes, N=8, A=2, B=64, M=8, a=1.0, b=0.05, c=0.02, sigma=0.0, seed=0, resident=False):
    rng = np.random.default_rng(seed)
    L = len(routes)
    batch = [routes[l][rng.integers(0, len(routes[l]), B)] for l in range(L)]
    jit = (lambda: float(rng.lognormal(0.0, sigma))) if sigma > 0 else (lambda: 1.0)
    # ---------------- barrier
    t_bar, busy_bar = 0.0, np.zeros(N)
    for l in range(L):
        att = c * B / A * max(jit() for _ in range(A))
        w = expert_work(batch[l], N, a, b) * np.array([jit() for _ in range(N)])
        busy_bar += w
        t_bar += att + w.max()
    # ---------------- streaming (event-driven, FIFO per engine)
    mb = np.array_split(np.arange(B), M)
    eng_free, att_free = np.zeros(N), np.zeros(A)
    busy_st = np.zeros(N)
    seen = set() if resident else None
    ready = [0.0] * M                       # time micro-batch m may start its next layer
    ev = [(0.0, m, 0) for m in range(M)]
    heapq.heapify(ev)
    done = 0.0
    while ev:
        t, m, l = heapq.heappop(ev)
        if l == L:
            done = max(done, t)
            continue
        ai = int(np.argmin(att_free))
        s = max(t, att_free[ai])
        att_free[ai] = s + c * len(mb[m]) * jit()
        t_att = att_free[ai]
        w = expert_work(batch[l][mb[m]], N, a, b, seen, l)
        fin = t_att
        for e in np.nonzero(w)[0]:
            s = max(t_att, eng_free[e])
            d = w[e] * jit()
            eng_free[e] = s + d
            busy_st[e] += d
            fin = max(fin, eng_free[e])
        heapq.heappush(ev, (fin, m, l + 1))
    return dict(barrier=round(t_bar, 2), stream=round(done, 2), speedup=round(t_bar / done, 3),
                util_barrier=round(float(busy_bar.sum() / (N * t_bar)), 3),
                util_stream=round(float(busy_st.sum() / (N * done)), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default="results/kimi_k31/gen_paris_q8pack.router.npz")
    ap.add_argument("--out", default="results/kimi_k31/ep_stream_sim.json")
    a = ap.parse_args()
    R = load_routes(a.routes)
    res = dict(label="ARCH discrete-event model on REAL Kimi K3.1 routes (92 MoE layers); abstract time units",
               routes=a.routes, cases=[])
    for resident in (False, True):
        for N in (4, 8, 16):
            for sigma in (0.0, 0.3, 0.6):
                for M in (1, 4, 8):
                    r = simulate(R, N=N, M=M, sigma=sigma, resident=resident)
                    res["cases"].append(dict(regime="weights resident on engines" if resident else
                                             "weights re-read per micro-batch", engines=N, microbatches=M,
                                             sigma=sigma, **{k: float(v) for k, v in r.items()}))
                    print(res["cases"][-1])
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
