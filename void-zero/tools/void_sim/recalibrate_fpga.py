#!/usr/bin/env python3
"""H1.7: recalibrate the simulator's FPGA preset from REAL board measurements.

Input JSON (written by the person running tests/test_fpga_backend.py on a real board):
  {"source": "hardware" | "hdl_simulation", "board": "...", "clock_mhz": 250.0, "lanes": 4,
   "qmv": [{"rows": 128, "groups": 32, "cycles": 1068}, ...],          # tile cycle counter (perf_cycles) per command
   "dma": [{"bytes": 1048576, "seconds": 0.0021}, ...],                # host<->board transfers, optional
   "power_w": null}                                                    # optional, from a power meter
Fit (least squares, nothing else is tuned):
  cycles = issue + per_block * ceil(rows / lanes) * groups               -> issue cycles, cycles per (row block, group)
  dma bytes/s = sum(bytes) / sum(seconds)                               -> dma_bytes_per_cycle at clock_mhz
Validation: every QMV point is re-predicted; acceptance = max relative error <= 20 % (docs/FINAL_ROADMAP.md H1.7),
otherwise the verdict is "MODEL_CHANGE_NEEDED" (the preset is NOT silently accepted).
A file with source != "hardware" can only produce a DRY RUN report: the preset it prints is labelled
"dry-run-from-<source>" and the tool refuses to write it as a measured preset.

    python3 tools/void_sim/recalibrate_fpga.py measurements.json --out results/h1/fpga_recal.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def fit(meas):
    lanes = int(meas["lanes"])
    pts = meas["qmv"]
    if len(pts) < 2:
        raise ValueError("need at least 2 QMV measurements of different sizes")
    x = np.array([math.ceil(p["rows"] / lanes) * p["groups"] for p in pts], float)
    y = np.array([p["cycles"] for p in pts], float)
    if np.ptp(x) == 0:
        raise ValueError("QMV measurements must cover different sizes")
    A = np.stack([np.ones_like(x), x], 1)
    (issue, per_block), *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = issue + per_block * x
    rel = np.abs(pred - y) / y
    clock = float(meas["clock_mhz"]) * 1e6
    dma = None
    if meas.get("dma"):
        b = sum(d["bytes"] for d in meas["dma"])
        s = sum(d["seconds"] for d in meas["dma"])
        dma = b / s / clock if s > 0 else None
    return dict(issue_cycles=float(issue), cycles_per_block_group=float(per_block),
                macs_per_lane_effective=64.0 / float(per_block) if per_block > 0 else None,
                dma_bytes_per_cycle=dma, max_rel_error=float(rel.max()), per_point_rel_error=rel.tolist())


def recalibrate(meas):
    src = meas.get("source")
    f = fit(meas)
    ok = f["max_rel_error"] <= 0.20
    from sim import PRESETS
    from dataclasses import asdict
    base = asdict(PRESETS["fpga_hbm_32t"])
    base.pop("kernel_curve", None)
    preset = dict(base)
    preset.update(name=("fpga_measured" if src == "hardware" else f"dry-run-from-{src}"),
                  clock_ghz=float(meas["clock_mhz"]) / 1e3, lanes_per_tile=int(meas["lanes"]),
                  macs_per_lane=f["macs_per_lane_effective"], issue_cycles=int(round(f["issue_cycles"])),
                  kernel_efficiency=1.0,
                  notes=f"H1.7 recalibration from {src} data ({meas.get('board', 'unknown board')})")
    if f["dma_bytes_per_cycle"]:
        preset["dma_bytes_per_cycle"] = f["dma_bytes_per_cycle"]
    verdict = ("ACCEPTED" if ok else "MODEL_CHANGE_NEEDED") if src == "hardware" else "DRY_RUN_NOT_HARDWARE"
    return dict(source=src, verdict=verdict, fit=f, preset=preset, power_w=meas.get("power_w"),
                label="MEASURED hardware" if src == "hardware" else "NOT a hardware measurement")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("measurements")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.measurements) as fh:
        meas = json.load(fh)
    r = recalibrate(meas)
    with open(a.out, "w") as fh:
        json.dump(r, fh, indent=1)
    print(r["verdict"], f"max rel error {r['fit']['max_rel_error']:.3f}")
    return 0 if r["verdict"] in ("ACCEPTED", "DRY_RUN_NOT_HARDWARE") else 1


if __name__ == "__main__":
    sys.exit(main())
