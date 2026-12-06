#!/usr/bin/env python3
"""Diagnose the multi-token verify discrepancy on REAL Kimi K3.1 weights (CPU): after the same prefill, decode the
reference continuation c0, c1 (a) one token per forward and (b) both in ONE forward (what verify() runs), dumping every
layer's attention input / output and FFN input / output.  Reports, per layer and token, the relative difference of each
dump and whether the routed experts are identical — i.e. the first layer / position where (b) leaves (a)."""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_kimi_pack as KP  # noqa: E402
from vz_kimi_precision_check import MemoHub  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="results/kimi_k31/gen_paris.json")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--fmt", default="q8", help="q8 (as verify_cost) or bf16 (KimiReal, no pack)")
    ap.add_argument("--out", default="results/kimi_k31/verify_diag.json")
    a = ap.parse_args()
    ref = json.load(open(a.ref))
    ids, c = ref["prompt_ids"], ref["generated_ids"][:2]
    hub = MemoHub()
    N = a.layers

    def mk():
        if a.fmt == "bf16":
            import vz_kimi_real as R
            return R.KimiReal(hub=hub, max_seq=len(ids) + 8)
        return KP.KimiPacked(fmt="q8", keep=8, hub=hub, max_seq=len(ids) + 8)
    A, B = mk(), mk()
    A.forward(ids, stop_after=N)
    B.forward(ids, stop_after=N)
    da = [{l: {} for l in range(N)} for _ in c]
    for i, t in enumerate(c):
        A.forward([t], dump=da[i], stop_after=N)
    db = {l: {} for l in range(N)}
    B.forward(list(c), dump=db, stop_after=N)
    rows = []
    p0 = len(ids)
    for l in range(N):
        for i in range(len(c)):
            r = dict(layer=l, token=i, kind="MLA/DSA" if l in A.full else "KDA")
            for k in ("attn_in", "attn_out", "ffn_in", "ffn_out"):
                x, y = np.asarray(da[i][l][k], np.float64)[-1], np.asarray(db[l][k], np.float64)[i]
                r[k] = float(np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-30))
            if l:
                ra, rb = A.routes.get((l, p0 + i)), B.routes.get((l, p0))
                r["routes_equal"] = None if ra is None or rb is None else sorted(ra["ids"][0]) == sorted(rb["ids"][i])
                if r["routes_equal"] is False:
                    r["experts_differ"] = sorted(set(ra["ids"][0]) ^ set(rb["ids"][i]))
            rows.append(r)
            print(r, flush=True)
    json.dump(dict(label="CPU diagnosis, real weights, first %d layers, %s" % (N, a.fmt), continuation=c, rows=rows),
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
