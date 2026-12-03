#!/usr/bin/env python3
"""Summarise Yosys synth_xilinx `stat` reports (the LAST block of each file = design total incl. submodules) into
results/a_items/synth_summary.json. These are pre-place-and-route RESOURCE ESTIMATES (no timing)."""
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse(path):
    txt = open(path).read()
    blk = txt.split("Number of cells:")[-1]
    cells = {m.group(1): int(m.group(2)) for m in re.finditer(r"^\s+(\w+)\s+(\d+)\s*$", blk, re.M)}
    return dict(LUT=sum(v for k, v in cells.items() if k.startswith("LUT")),
                FF=sum(v for k, v in cells.items() if k.startswith("FD")),
                DSP=cells.get("DSP48E2", 0),
                BRAM36_equiv=cells.get("RAMB36E2", 0) + cells.get("RAMB18E2", 0) / 2,
                LUTRAM=sum(v for k, v in cells.items() if k.startswith("RAM") and not k.startswith("RAMB")),
                CARRY8=cells.get("CARRY8", 0))


def main(paths):
    out = {os.path.basename(p)[len("synth_xcup_"):-4]: parse(p) for p in paths}
    os.makedirs(os.path.join(ROOT, "results", "a_items"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "a_items", "synth_summary.json"), "w") as f:
        json.dump(dict(label="SYNTH-EST: yosys synth_xilinx -family xcup, no P&R, no timing", designs=out), f, indent=1)
    for k, v in out.items():
        print(f"{k:28s} {v}")


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, "results", "a_items", "hdl", "synth_xcup_*.txt"))))
