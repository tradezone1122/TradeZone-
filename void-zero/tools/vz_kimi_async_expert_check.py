#!/usr/bin/env python3
"""VOID ZERO — S19 check on REAL Kimi K3.1 weights (CPU): non-blocking routed-expert fetch.

A = pre-S19 path (expert weights fetched synchronously after routing: compute thread blocked for the whole fetch).
B = S19 path (fetch issued on its own pool right after routing, in chunks; the MoE latent projection and the shared
    expert run meanwhile, and the next layer's dense prefetch keeps running on hub.bg; experts computed as chunks land).
First N layers, prefill of the reference prompt + D teacher-forced decode tokens.  Runs alternate A,B,A,B... to spread
network noise.  Checks: every phase's hidden state bit-identical A vs B (and vs every other round); records wall time,
compute-thread wait on experts, overlap compute.  Numbers are CPU (4-core container, weights over the network).
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_kimi_pack as KP  # noqa: E402
import vz_kimi_real as R  # noqa: E402


def run(ids, gen, layers, dec, async_experts, chunk):
    m = KP.KimiPacked(fmt="q8", keep=8, max_seq=len(ids) + dec + 8, async_experts=async_experts, expert_chunk=chunk)
    out = []
    for ph, toks in [("prefill", ids)] + [(f"decode{i + 1}", [gen[i]]) for i in range(dec)]:
        n0 = len(m.trace)
        t = time.perf_counter()
        h = m.forward(toks, stop_after=layers)
        tr = [x for x in m.trace[n0:] if "experts" in x]
        out.append(dict(phase=ph, wall_s=round(time.perf_counter() - t, 2),
                        expert_wait_s=round(sum(x["expert_fetch_s"] for x in tr), 2),
                        overlap_compute_s=round(sum(x.get("overlap_compute_s", 0) for x in tr), 2),
                        expert_compute_s=round(sum(x["expert_compute_s"] for x in tr), 2),
                        dense_wait_s=round(sum(x["wait_s"] for x in m.trace[n0:]), 2),
                        experts=sum(x["experts"] for x in tr), expert_bytes=sum(x["expert_bytes"] for x in tr),
                        hidden=h))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="results/kimi_k31/gen_paris.json")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--decode", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--out", default="results/kimi_k31/async_expert_check.json")
    a = ap.parse_args()
    ref = json.load(open(a.ref))
    ids, gen = ref["prompt_ids"], ref["generated_ids"]
    runs = []
    for r in range(a.rounds):
        for mode in (False, True):
            t = time.perf_counter()
            runs.append(dict(round=r, mode="B_async" if mode else "A_blocking",
                             phases=run(ids, gen, a.layers, a.decode, mode, a.chunk)))
            print(r, runs[-1]["mode"], round(time.perf_counter() - t, 1), "s",
                  [(p["phase"], p["wall_s"], p["expert_wait_s"]) for p in runs[-1]["phases"]], flush=True)
    base = runs[0]["phases"]
    ident = all(np.array_equal(p["hidden"], b["hidden"]) for x in runs for p, b in zip(x["phases"], base))
    summ = {}
    for mode in ("A_blocking", "B_async"):
        xs = [x for x in runs if x["mode"] == mode]
        summ[mode] = {ph: {k: round(float(np.mean([x["phases"][i][k] for x in xs])), 3)
                           for k in ("wall_s", "expert_wait_s", "overlap_compute_s", "expert_compute_s", "dense_wait_s")}
                      for i, ph in enumerate(p["phase"] for p in base)}
    for x in runs:
        for p in x["phases"]:
            p.pop("hidden")
    res = dict(label="CPU (4-core container, real weights over the network); first N layers; mean over rounds",
               layers=a.layers, decode=a.decode, rounds=a.rounds, chunk=a.chunk, bit_identical_all_runs=ident,
               mean=summ, runs=runs, max_rss_mb=R.rss_mb())
    print(json.dumps(dict(bit_identical_all_runs=ident, mean=summ), indent=1))
    json.dump(res, open(a.out, "w"), indent=1)
    sys.exit(0 if ident else 1)


if __name__ == "__main__":
    main()
