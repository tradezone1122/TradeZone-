#!/usr/bin/env python3
"""X1 / X2 / X5 on REAL Kimi K3.1 weights (CPU compute; weights memoised so only compute is timed).

Configurations on the first N layers, prefill of the reference prompt + D teacher-forced decode tokens, each run twice
(the second, warm run is reported):
  base      : in-order execution (current executor)
  shortcut  : X1 — BF16 router read in place (vz_matmul_bf16) + compute-ready residency of the MLA absorbed matrices
  graph2/4  : X2/X5 — KDA block as a dependency graph on 2 / 4 workers (identical operations)
  all       : shortcut + graph2
Per config: compute seconds per phase, hidden-state identity / relative error vs base, routing agreement vs base, and
for the graph runs serial time, critical path and wall per KDA block (critical path = bound for spatial execution on
parallel VOID engines; ARCH).  Label: CPU (this 4-core container).
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_kimi_pack as KP  # noqa: E402
import vz_kimi_real as R  # noqa: E402
from vz_kimi_precision_check import MemoHub  # noqa: E402

CFG = {"base": {}, "shortcut": dict(bf16=True, derived=True), "graph2": dict(workers=2),
       "graph4": dict(workers=4), "all": dict(bf16=True, derived=True, workers=2)}


def one(hub, cfg, ids, gen, layers, dec):
    R.KimiReal.BF16_KERNEL = bool(cfg.get("bf16"))
    m = KP.KimiPacked(fmt="q8", keep=8, hub=hub, max_seq=len(ids) + dec + 8)
    if cfg.get("derived"):
        m.derived = {}
    m.kda_workers = cfg.get("workers", 0)
    hs, ts = [], []
    for toks in [ids] + [[gen[i]] for i in range(dec)]:
        t = time.perf_counter()
        hs.append(np.array(m.forward(toks, stop_after=layers), np.float64))
        ts.append(round(time.perf_counter() - t, 3))
    R.KimiReal.BF16_KERNEL = False
    return hs, ts, {k: v["ids"] for k, v in m.routes.items()}, getattr(m, "graph_stats", [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="results/kimi_k31/gen_paris.json")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--decode", type=int, default=2)
    ap.add_argument("--out", default="results/kimi_k31/exec_arch.json")
    a = ap.parse_args()
    ref = json.load(open(a.ref))
    ids, gen = ref["prompt_ids"], ref["generated_ids"]
    hub = MemoHub()
    one(hub, {}, ids, gen, a.layers, a.decode)                  # load every weight once (network)
    rows, base = [], None
    for name, cfg in CFG.items():
        runs = [one(hub, cfg, ids, gen, a.layers, a.decode) for _ in range(2)]
        hs, ts, rt, gs = runs[1]
        if base is None:
            base = (hs, rt)
        err = [float(np.linalg.norm(h - b) / np.linalg.norm(b)) for h, b in zip(hs, base[0])]
        agree = float(np.mean([len(set(r) & set(rt[k][i])) / len(r) for k, v in base[1].items()
                               for i, r in enumerate(v)]))
        row = dict(config=name, compute_s_per_phase=ts, total_s=round(sum(ts), 3),
                   identical_to_base=all(np.array_equal(h, b) for h, b in zip(hs, base[0])),
                   rel_err_max=round(max(err), 9), route_agreement=round(agree, 5))
        if gs:
            dec = [g for g in gs if g["T"] == 1]
            row["kda_block_decode"] = dict(serial_s=round(sum(g["serial_s"] for g in dec), 4),
                                           critical_path_s=round(sum(g["critical_path_s"] for g in dec), 4),
                                           wall_s=round(sum(g["wall_s"] for g in dec), 4))
            row["kda_block_prefill"] = {k: round(sum(g[k] for g in gs if g["T"] > 1), 4)
                                        for k in ("serial_s", "critical_path_s", "wall_s")}
        rows.append(row)
        print(row, flush=True)
    b = rows[0]["total_s"]
    for r in rows[1:]:
        r["speedup_vs_base"] = round(b / r["total_s"], 3)
    json.dump(dict(label="CPU compute only (weights memoised), first %d layers, warm run" % a.layers, rows=rows,
                   max_rss_mb=R.rss_mb()), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
