#!/bin/bash
# Formal proof of rtl/vzp1_async_fifo.sv with two arbitrary clocks (formal/fv_vzp1_async_fifo.sv).
# yosys clk2fflogic + yosys-smtbmc (z3): BMC to depth $1 (default 20 solver steps; every clock edge takes >= 2 steps)
# and k-induction of depth $2 (default 12). Usage: fv_vzp1_async_fifo.sh [bmc_depth] [ind_depth] [bmc|ind|both]
set -e
HW=$(cd "$(dirname "$0")/.." && pwd)
O=${TMPDIR:-/tmp}/fv_vzp1_fifo; mkdir -p $O
D=${1:-20}; K=${2:-12}; MODE=${3:-both}
yosys -q -p "read_verilog -sv -formal -DVZP1_FIFO_FORMAL $HW/rtl/vzp1_async_fifo.sv $HW/formal/fv_vzp1_async_fifo.sv; prep -top fv_vzp1_async_fifo; clk2fflogic; opt_clean; write_smt2 -wires $O/m.smt2"
if [ $MODE != ind ]; then
yosys-smtbmc -s z3 --presat -t $D $O/m.smt2 > $O/bmc.log && echo "BMC depth $D: PASS" || { tail -5 $O/bmc.log; echo "BMC FAIL"; exit 1; }
fi
if [ $MODE != bmc ]; then
yosys-smtbmc -s z3 --presat -i -t $K $O/m.smt2 > $O/ind.log && echo "k-induction depth $K: PASS (PROVEN)" || { tail -5 $O/ind.log; echo "induction not closed at depth $K"; exit 2; }
fi
