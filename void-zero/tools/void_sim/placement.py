#!/usr/bin/env python3
"""Expert placement study (SIMULATED): how many tile groups should hold the experts? 1 group = every expert striped
over all tiles (experts run one after another on the whole chip); G groups = each expert row-split over tiles/G tiles
(experts of different groups run concurrently, experts mapped to the same group serialise).
    python3 tools/void_sim/placement.py --out results/phase16/expert_placement.json"""
import argparse, dataclasses, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from run_programs import run_program
from sim import PRESETS, Sim
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
r = run_program("olmoe")
out = dict(label="SIMULATED", program="olmoe decode (16 steps) and prefill (64)", correct_vs_engine=r["identical"], presets={})
for p in ("fpga_hbm_32t", "void_pim_128t"):
    rows = {}
    for g in (1, 2, 4, 8, 16, 32):
        base = PRESETS[p]
        if g > base.tiles:
            continue
        arch = dataclasses.replace(base, expert_groups=g)
        sd, sp = Sim(arch).run(r["tr_dec"]), Sim(arch).run(r["tr_pre"])
        tot = sd["cycles"] * arch.tiles
        rows[g] = dict(decode_ms_per_token=sd["seconds"] / 16 * 1e3, prefill_ms_per_token=sp["seconds"] / 64 * 1e3,
                       idle_tile_share=sd["idle_tile_cycles"] / tot, mac_utilization=sd["mac_utilization"],
                       bank_bw_utilization=sd["bank_bw_utilization"])
        print(p, g, {k: round(v, 3) for k, v in rows[g].items()}, file=sys.stderr)
    out["presets"][p] = rows
json.dump(out, open(a.out, "w"), indent=1)
