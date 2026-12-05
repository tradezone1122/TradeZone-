#!/usr/bin/env python3
"""VOID MULTI-TOKEN ENGINE — cost of verifying T tokens in ONE pass on REAL Kimi K3.1 weights (CPU) + rollback check.

First N layers (default 4).  After the prefill of the reference prompt, a pass over T tokens (the reference continuation:
committed token + T-1 "drafts") is run with per-token KDA snapshots (`KimiReal.verify`), for T = 1..Tmax.  Weights are
read once over the network into a memo cache, so the timed part is compute only; bytes are counted per pass:
dense bytes (the same for every T) and routed-expert bytes (union of the T tokens' experts per layer, real routes).
Checks on real weights:
  * the hidden rows of a T-token pass equal sequential T = 1 decoding within fp tolerance (rel. error reported);
  * rollback(a) followed by the next token equals sequential decoding of the first a tokens + that token.
Output: per T — dense bytes, expert bytes, experts per MoE layer, compute seconds; the laptop time per pass is then
ARCH = bytes / storage bandwidth + compute (bandwidth is a parameter: nothing here measures the laptop SSD).
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_kimi_pack as KP  # noqa: E402
import vz_kimi_real as R  # noqa: E402
from vz_kimi_precision_check import MemoHub  # noqa: E402


def model(hub, n):
    return KP.KimiPacked(fmt="q8", keep=8, hub=hub, max_seq=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="results/kimi_k31/gen_paris.json")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--tmax", type=int, default=4)
    ap.add_argument("--out", default="results/kimi_k31/verify_cost.json")
    a = ap.parse_args()
    ref = json.load(open(a.ref))
    ids, gen = ref["prompt_ids"], ref["generated_ids"]
    cont = (gen + gen)[:a.tmax]                     # reference continuation (repeated if shorter than Tmax)
    hub = MemoHub()
    n = len(ids) + 2 * a.tmax + 8
    # sequential reference: prefill, then T = 1 steps over the continuation
    ms = model(hub, n)
    ms.forward(ids, stop_after=a.layers)
    seq = [np.array(ms.forward([t], stop_after=a.layers), np.float64) for t in cont]
    rows = []
    for T in range(1, a.tmax + 1):
        reps = []
        for rep in range(2):                        # rep 0 warms caches (memo already holds the weights after T=1)
            m = model(hub, n)
            m.forward(ids, stop_after=a.layers)
            m.trace.clear()
            t = time.perf_counter()
            h = np.array(m.verify(cont[:T], stop_after=a.layers), np.float64)
            reps.append(time.perf_counter() - t)
        tr = [x for x in m.trace if isinstance(x, dict) and "experts" in x]
        dense = sum(x.get("dense_bytes", 0) for x in m.trace if isinstance(x, dict))
        eb = sum(x["expert_bytes"] for x in tr)
        err = max(float(np.linalg.norm(h[i] - seq[i][0]) / np.linalg.norm(seq[i][0])) for i in range(T))
        row = dict(T=T, compute_s=round(min(reps), 3), dense_bytes=int(dense), expert_bytes=int(eb),
                   experts_per_moe_layer=round(float(np.mean([x["experts"] for x in tr])), 2),
                   max_rel_err_vs_sequential=round(err, 7))
        if T >= 2:                                  # rollback check: keep a = T-1 tokens, then feed the last one
            m.rollback(T - 1)
            hn = np.array(m.forward([cont[T - 1]], stop_after=a.layers), np.float64)[0]
            row["rollback_rel_err"] = round(float(np.linalg.norm(hn - seq[T - 1][0]) / np.linalg.norm(seq[T - 1][0])), 7)
        rows.append(row)
        print(row, flush=True)
    res = dict(label="CPU compute (weights memoised; 4-core container) + exact bytes per pass; first %d layers" % a.layers,
               continuation=cont, rows=rows, hub=hub.stats(), max_rss_mb=R.rss_mb())
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
