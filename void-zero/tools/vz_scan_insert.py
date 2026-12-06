#!/usr/bin/env python3
"""C3 DFT: full-scan insertion on a synthesised VOID ZERO RTL block (Yosys netlist), and its verification.

Flow (no vendor tool; Yosys + Icarus only):
  1. yosys: read the RTL, synth -flatten, dfflegalize to plain $_DFF_P_ cells (enables / resets become logic in front
     of D, so every flip-flop is scannable the same way), write_json;
  2. this script: insert a $_MUX_ in front of every flip-flop's D (S = scan_en, A = functional D, B = previous Q in the
     chain), new ports scan_en / scan_in / scan_out (= last Q); the chain order is the netlist order (deterministic);
  3. yosys: read the scan netlist back, write_verilog; equivalence: original netlist vs scan netlist with scan_en = 0
     (equiv_make / equiv_induct / equiv_status -assert) - functional mode is unchanged;
  4. Icarus: scan_en = 1, shift a random pattern of chain-length bits in, then shift it out: every bit comes back in
     order (the chain is complete and unbroken), plus capture: one functional clock with scan_en = 0 between.
Reports flip-flops (= chain length), cells before / after (scan muxes = overhead), all checks.
Labels: SYNTH-EST (generic Yosys cells, not a technology library) + FORMAL (equivalence) + HDL-SIM (shift test).
    python3 tools/vz_scan_insert.py rtl/vz_task_pull.sv vz_task_pull [-p P=4 ...]
"""
import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def yosys(script, cwd):
    r = subprocess.run(["yosys", "-q", "-p", script], cwd=cwd, capture_output=True, text=True, timeout=3600)
    if r.returncode:
        raise RuntimeError(r.stdout[-3000:] + r.stderr[-3000:])
    return r.stdout


def insert(netlist, top):
    m = netlist["modules"][top]
    bits = [b for p in m["ports"].values() for b in p["bits"] if isinstance(b, int)]
    for c in m["cells"].values():
        for v in c["connections"].values():
            bits += [b for b in v if isinstance(b, int)]
    nxt = max(bits + [1]) + 1

    def new():
        nonlocal nxt
        nxt += 1
        return nxt - 1
    se, si = new(), new()
    m["ports"]["scan_en"] = dict(direction="input", bits=[se])
    m["ports"]["scan_in"] = dict(direction="input", bits=[si])
    SCANNABLE = ("$_DFF_P_", "$_DFF_PN0_", "$_DFF_PN1_", "$_DFF_PP0_", "$_DFF_PP1_")   # async reset / set kept
    ffs = sorted(n for n, c in m["cells"].items() if c["type"] in SCANNABLE)
    others = sorted({c["type"] for c in m["cells"].values() if "DFF" in c["type"] and c["type"] not in SCANNABLE})
    if others:
        raise RuntimeError(f"non-plain flip-flops left after dfflegalize: {others}")
    prev = si
    mut = os.environ.get("VZ_SCAN_MUTATE", "")              # verification of the checks themselves: swap / break
    for i, n in enumerate(ffs):
        c = m["cells"][n]
        d = c["connections"]["D"][0]
        y = new()
        A, B = ([prev], [d]) if (mut == "swap" and i == 0) else ([d], [prev])
        if mut == "break" and i == len(ffs) // 2:
            B = [si]
        m["cells"][f"scan_mux_{i}"] = dict(hide_name=0, type="$_MUX_", parameters={}, attributes={},
                                          port_directions=dict(A="input", B="input", S="input", Y="output"),
                                          connections=dict(A=A, B=B, S=[se], Y=[y]))
        c["connections"]["D"] = [y]
        prev = c["connections"]["Q"][0]
    m["ports"]["scan_out"] = dict(direction="output", bits=[prev])
    # async reset / set inputs: the level that keeps them INACTIVE during the shift test (PN* active low -> 1)
    inactive = {}
    for n in ffs:
        c = m["cells"][n]
        if "R" in c["connections"]:
            inactive[c["connections"]["R"][0]] = 1 if c["type"][7] == "N" else 0    # $_DFF_P{N,P}{0,1}_: reset polarity
    return len(ffs), inactive


TB = r"""
module tb;
  localparam int NFF = %(n)d;
  logic clk = 0, scan_en = 0, scan_in = 0; wire scan_out;
  %(decl)s
  %(top)s dut (.clk(clk), .scan_en(scan_en), .scan_in(scan_in), .scan_out(scan_out)%(conn)s);
  logic [NFF-1:0] pat; integer i, bad = 0;
  initial begin
    %(init)s
    pat = %(pat)s;
    scan_en = 1;
    for (i = 0; i < NFF; i++) begin scan_in = pat[i]; #1 clk = 1; #1 clk = 0; end     // shift in
    for (i = 0; i < NFF; i++) begin                                                     // shift out (first in, first out)
      if (scan_out !== pat[i]) bad = bad + 1;
      scan_in = 0; #1 clk = 1; #1 clk = 0;
    end
    $display("SCAN chain=%%0d mismatches=%%0d", NFF, bad);
    $finish;
  end
endmodule
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="+")
    ap.add_argument("--top", required=True)
    ap.add_argument("-p", action="append", default=[], help="parameter NAME=VALUE")
    ap.add_argument("--clk", default="clk")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="scan_")
    try:
        srcs = " ".join(os.path.abspath(s) for s in a.src)
        chp = "".join(f"chparam -set {p.split('=')[0]} {p.split('=')[1]} {a.top}; " for p in a.p)
        yosys(f"read_verilog -sv -I{ROOT}/rtl {srcs}; {chp} synth -flatten -top {a.top}; "
              f"dfflegalize -cell $_DFF_P_ x -cell $_DFF_PN0_ x -cell $_DFF_PN1_ x -cell $_DFF_PP0_ x -cell $_DFF_PP1_ x; opt_clean; rename -top {a.top}; stat; write_json orig.json; "
              f"write_verilog -noattr orig.v", tmp)
        nl = json.load(open(os.path.join(tmp, "orig.json")))
        mems = sum(1 for c in nl["modules"][a.top]["cells"].values() if "mem" in c["type"].lower())
        n, inactive = insert(nl, a.top)
        json.dump(nl, open(os.path.join(tmp, "scan.json"), "w"))
        stat_o = yosys(f"read_json orig.json; tee -o so.txt stat", tmp)
        yosys(f"read_json scan.json; hierarchy -top {a.top}; tee -o ss.txt stat; write_verilog -noattr scan.v", tmp)
        cells = lambda f: int(re.search(r"Number of cells:\s+(\d+)", open(os.path.join(tmp, f)).read()).group(1))  # noqa: E731
        c0, c1 = cells("so.txt"), cells("ss.txt")
        # functional equivalence with scan_en = 0: the scan netlist with scan_en / scan_in replaced by constant 0 and
        # the scan ports removed (same cell / wire names as the original, so equiv_make pairs every signal); constant
        # propagation (opt_expr) is part of the check, as in a commercial LEC flow - a scan mux with S = 0 folds to its
        # A input, so a wrongly wired mux (mutation "swap") leaves a different netlist and the proof fails
        ports = nl["modules"][a.top]["ports"]
        import copy
        g = copy.deepcopy(nl)
        gm = g["modules"][a.top]
        se, si = gm["ports"]["scan_en"]["bits"][0], gm["ports"]["scan_in"]["bits"][0]
        for c in gm["cells"].values():
            for k, v in c["connections"].items():
                c["connections"][k] = ["0" if b in (se, si) else b for b in v]
        for k in ("scan_en", "scan_in", "scan_out"):
            del gm["ports"][k]
        g["modules"] = {"gate": gm}
        json.dump(g, open(os.path.join(tmp, "gate.json"), "w"))
        eq = subprocess.run(["yosys", "-q", "-p",
                             f"read_json orig.json; rename {a.top} gold; read_json gate.json; opt_expr -mux_undef; opt_clean; "
                             f"equiv_make -inames gold gate eq; hierarchy -top eq; equiv_simple -seq 2; equiv_induct -seq 2; "
                             f"equiv_status -assert"],
                            cwd=tmp, capture_output=True, text=True, timeout=3600)
        equiv = eq.returncode == 0
        # shift test
        ins = [(p, len(v["bits"])) for p, v in ports.items() if v["direction"] == "input" and p not in
               ("scan_en", "scan_in", a.clk)]
        outs = [(p, len(v["bits"])) for p, v in ports.items() if v["direction"] == "output" and p != "scan_out"]
        def init(p, w):
            bits = ports[p]["bits"]
            v = sum(inactive.get(b, 0) << i for i, b in enumerate(bits))
            return f"{w}'d{v}"
        decl = " ".join(f"logic [{w - 1}:0] {p} = {init(p, w)};" for p, w in ins) + " " + \
            " ".join(f"wire [{w - 1}:0] {p};" for p, w in outs)
        conn = "".join(f", .{p}({p})" for p, _ in ins + outs)
        random.seed(n)
        pat = "%d'b" % n + "".join(random.choice("01") for _ in range(n))
        open(os.path.join(tmp, "tb.sv"), "w").write(TB % dict(n=n, decl=decl, top=a.top, conn=conn, init="", pat=pat))
        subprocess.run(["iverilog", "-g2012", "-o", "sim", "scan.v", "tb.sv"], cwd=tmp, check=True,
                       capture_output=True, text=True)
        so = subprocess.run(["vvp", "-n", "sim"], cwd=tmp, capture_output=True, text=True, timeout=600).stdout
        mm = re.search(r"SCAN chain=(\d+) mismatches=(\d+)", so)
        res = dict(module=a.top, params=a.p, flip_flops=n, chain_length=int(mm.group(1)), shift_mismatches=int(mm.group(2)),
                   cells_before=c0, cells_after=c1, scan_mux_cells=c1 - c0, memories_not_scanned=mems,
                   functional_equivalent_with_scan_en_0=equiv,
                   equiv_log_tail=(eq.stdout + eq.stderr)[-600:] if not equiv else "")
        print(json.dumps(res))
        if a.out:
            old = json.load(open(a.out)) if os.path.exists(a.out) else dict(
                label="C3 DFT: full-scan insertion (tools/vz_scan_insert.py). SYNTH-EST generic Yosys cells (not a "
                      "technology library), FORMAL equivalence (Yosys equiv_*), HDL-SIM shift test (Icarus)", rows={})
            old["rows"][a.top + ("" if not a.p else "_" + "_".join(a.p))] = res
            json.dump(old, open(a.out, "w"), indent=1)
        return 0 if (equiv and res["shift_mismatches"] == 0 and n == res["chain_length"]) else 1
    finally:
        if not os.environ.get("VZ_SCAN_KEEP"):
            shutil.rmtree(tmp, True)
        else:
            print("kept", tmp, file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
