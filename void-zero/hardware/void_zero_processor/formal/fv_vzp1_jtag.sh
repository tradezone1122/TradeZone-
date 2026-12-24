#!/bin/bash
# Formal proof of the TAP / debug-module properties in rtl/vzp1_jtag.sv (`ifdef FORMAL block).
# yosys -> SMT2 -> yosys-smtbmc (z3): BMC depth 12 from any initial state (registers without an initial value are
# free), then k-induction depth 12 (a pass = the properties hold in every reachable state: PROVEN).
# (yosys 'sat -set-init-undef' reports a spurious base-case failure through its x-value semantics; not used.)
set -e
HW=$(cd "$(dirname "$0")/.." && pwd)
O=${TMPDIR:-/tmp}/fv_vzp1_jtag; mkdir -p $O
yosys -q -p "read_verilog -sv -formal -DFORMAL $HW/rtl/vzp1_jtag.sv; prep -top vzp1_jtag; async2sync; dffunmap; write_smt2 -wires $O/m.smt2"
yosys-smtbmc -s z3 -t 12 $O/m.smt2 > $O/bmc.log && echo "BMC depth 12: PASS" || { tail -5 $O/bmc.log; echo "BMC FAIL"; exit 1; }
yosys-smtbmc -s z3 -i -t 12 $O/m.smt2 > $O/ind.log && echo "k-induction depth 12: PASS -> TAP properties PROVEN" || { tail -5 $O/ind.log; echo "induction FAIL"; exit 2; }
