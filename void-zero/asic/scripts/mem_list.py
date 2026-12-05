#!/usr/bin/env python3
"""VOID ZERO — list every inferred memory ($mem_v2 cell) of vz_engine2_axi: module, memory, words x width, ports.
SYNTH-EST input for the SRAM compiler step (asic/README.md step 3).  Run from rtl/:
    python3 ../asic/scripts/mem_list.py ../results/a_items/asic_mem_list.json
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RTL = os.path.join(HERE, "..", "..", "rtl")


def num(v):
    return int(v.split("'")[1], 2) if "'" in v else int(v)


def main():
    out = subprocess.run(["yosys", "-q", "-s", os.path.join(HERE, "mem_list.ys")], cwd=RTL, capture_output=True,
                         text=True, check=True).stdout
    rows, mod, cur = [], None, None
    for line in out.splitlines():
        m = re.match(r"\s*module (\S+)", line)
        if m:
            mod = m.group(1)
        m = re.match(r"\s*cell \$mem_v2 (\S+)", line)
        if m:
            cur = dict(module=mod, cell=m.group(1))
            rows.append(cur)
        m = re.match(r"\s*parameter \\(MEMID|SIZE|WIDTH|RD_PORTS|WR_PORTS) (\S+)", line)
        if m and cur is not None:
            k, v = m.group(1), m.group(2)
            cur[k.lower()] = v.strip('"') if k == "MEMID" else num(v)
    for r in rows:
        r["bits"] = r["size"] * r["width"]
    json.dump(dict(label="SYNTH-EST (Yosys elaboration, small engine parameters L 2 AW 10 DMAX 16, QMX 1): inferred "
                         "memories = SRAM macro list", memories=rows, count=len(rows),
                   total_bits=sum(r["bits"] for r in rows)), open(sys.argv[1], "w"), indent=1)
    print(len(rows), sum(r["bits"] for r in rows))


if __name__ == "__main__":
    main()
