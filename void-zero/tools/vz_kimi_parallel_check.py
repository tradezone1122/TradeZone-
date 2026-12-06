#!/usr/bin/env python3
"""VOID MASSIVE PARALLEL on REAL Kimi K3.1 weights (CPU): routed experts computed by N logical workers on P physical
workers inside the real executor, vs the serial expert path.

First N layers (default 4: KDA + dense MLP, KDA + MoE, KDA + MoE, MLA/DSA + MoE), prefill of the reference prompt and
D teacher-forced decode tokens; Q8 dense pack, MXFP4 experts as stored.  Per configuration: hidden states after layer
N compared with the serial path (bit-identical required), expert compute seconds (the part this engine changes),
logical-worker imbalance, physical utilisation, activation bytes between physical workers, tasks.  Weights are memoised
up to VZ_MEMO_GB (rest re-read; same bytes).  Label: CPU (4-core container) — the logical / physical split is real
execution on threads, not engine hardware.
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_kimi_pack as KP  # noqa: E402
import vz_kimi_real as R  # noqa: E402
import vz_parallel_exec as PX  # noqa: E402
from vz_kimi_precision_check import MemoHub  # noqa: E402


def run(hub, ids, gen, layers, dec, par):
    m = KP.KimiPacked(fmt="q8", keep=8, hub=hub, max_seq=len(ids) + dec + 8)
    m.par = par
    hs, ec, wall = [], 0.0, 0.0
    for toks in [ids] + [[gen[i]] for i in range(dec)]:
        m.trace.clear()
        t = time.perf_counter()
        hs.append(np.array(m.forward(toks, stop_after=layers), np.float32))
        wall += time.perf_counter() - t
        ec += sum(x.get("expert_compute_s", 0) or 0 for x in m.trace if isinstance(x, dict))
    return hs, ec, wall, {k: v["ids"] for k, v in m.routes.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="results/kimi_k31/gen_paris.json")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--decode", type=int, default=2)
    ap.add_argument("--units", default="16,64,256,512,1600")
    ap.add_argument("--physical", type=int, default=4)
    ap.add_argument("--sched", default="static,dynamic", help="logical -> physical mapping(s) to measure")
    ap.add_argument("--out", default="results/kimi_k31/parallel_check.json")
    a = ap.parse_args()
    ref = json.load(open(a.ref))
    ids, gen = ref["prompt_ids"], ref["generated_ids"]
    hub = MemoHub()
    run(hub, ids, gen, a.layers, a.decode, None)                     # warm-up: fills the memo
    H0, ec0, w0, rt0 = run(hub, ids, gen, a.layers, a.decode, None)
    rows = [dict(config="serial (current executor)", logical=1, physical=1, expert_compute_s=round(ec0, 3),
                 wall_s=round(w0, 2), identical=True)]
    print(rows[-1], flush=True)
    for n in [int(x) for x in a.units.split(",")]:
        for sched in a.sched.split(","):
            par = PX.ParallelExperts(n, a.physical, sched=sched)
            H, ec, w, rt = run(hub, ids, gen, a.layers, a.decode, par)
            same = all(np.array_equal(h, h0) for h, h0 in zip(H, H0)) and rt == rt0
            sm = {("engine_" + k if k == "wall_s" else k): v for k, v in par.summary().items()}   # no key clash
            rows.append(dict(config="parallel", **sm, expert_compute_s=round(ec, 3), wall_s=round(w, 2),
                             expert_speedup_vs_serial=round(ec0 / ec, 3) if ec > 0 else None, identical=bool(same),
                             max_abs_diff=float(max(np.abs(h - h0).max() for h, h0 in zip(H, H0)))))
            print(rows[-1], flush=True)
    json.dump(dict(label="CPU (real Kimi K3.1 weights, first %d layers, prefill + %d decode; %d physical threads; "
                         "vz_matmul is itself OpenMP-parallel)" % (a.layers, a.decode, a.physical),
                   rows=rows, hub=hub.stats(), max_rss_mb=R.rss_mb()), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
