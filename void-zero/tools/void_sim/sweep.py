#!/usr/bin/env python3
"""Bottleneck sensitivity of the SIMULATED architecture: replay the same real OLMoE decode trace with one resource
changed at a time (x2 bank bandwidth, x2 lanes, x2 NoC, /10 issue+sync overhead, x2 attention, capacity / 4, ...)
and report the change in simulated time per token. All numbers SIMULATED.

    python3 tools/void_sim/sweep.py --out results/phase11/sweep.json
"""
import argparse
import dataclasses
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_programs import run_program  # noqa: E402
from sim import PRESETS, Sim  # noqa: E402

CHANGES = {
    "baseline": {},
    "bank_bw_x2": {"bank_bytes_per_cycle": 2.0},
    "lanes_x2": {"lanes_per_tile": 2.0},
    "noc_x2": {"noc_bytes_per_cycle": 2.0},
    "issue_sync_div10": {"issue_cycles": 0.1, "sync_cycles": 0.1},
    "attention_x2": {"att_macs_per_cycle": 2.0, "kv_bytes_per_cycle": 2.0},
    "vector_x2": {"vec_ops_per_cycle": 2.0},
    "capacity_div4": {"bank_capacity_mb": 0.25},
    "efficiency_1.0": {"kernel_efficiency": None},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program", default="olmoe")
    ap.add_argument("--presets", nargs="+", default=["fpga_hbm_32t", "void_pim_128t"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = run_program(a.program)
    out = dict(label="SIMULATED sensitivity (one change at a time) on a real decode trace", program=a.program,
               correct_vs_engine=r["identical"], presets={})
    for p in a.presets:
        base = PRESETS[p]
        rows = {}
        for name, ch in CHANGES.items():
            kw = {}
            for k, f in ch.items():
                v = getattr(base, k)
                kw[k] = 1.0 if f is None else (type(v)(max(1, round(v * f))) if isinstance(v, int) else v * f)
            arch = dataclasses.replace(base, **kw)
            st = Sim(arch).run(r["tr_dec"])
            rows[name] = dict(ms_per_token=st["seconds"] / r["decode"] * 1e3, limiter=st["limiter"],
                              dma_MB_per_token=st["weight_bytes_dma"] / r["decode"] / 1e6)
        b = rows["baseline"]["ms_per_token"]
        for v in rows.values():
            v["speedup_vs_baseline"] = b / v["ms_per_token"]
        out["presets"][p] = rows
        print(p, {k: round(v["speedup_vs_baseline"], 3) for k, v in rows.items()}, file=sys.stderr)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
