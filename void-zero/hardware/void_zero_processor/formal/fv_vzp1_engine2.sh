#!/bin/bash
# VZP-1: the engine2 sequencer properties (rtl/vz_engine2.sv `ifdef FORMAL, script rtl/formal/fv_engine2.ys, unchanged
# properties) re-proven for the VZP-1 build options: IMEM 0/1 (program memory in flip-flops / SRAM macro, which adds
# the FW fetch-wait state) x XU 0/1 (attention / MoE / top-k units built or not). Sub-units and the macro are deleted:
# their outputs (incl. the macro read data) are free inputs every cycle. Yosys SAT temporal induction, 20 steps.
# Usage: fv_vzp1_engine2.sh [IMEM XU]  (default: all four).  Prints "IMEM=i XU=x PROVEN" or "... FAILED".
set -u
here=$(cd "$(dirname "$0")" && pwd)
rtl=$(cd "$here/../../../rtl" && pwd)
sram="$here/../rtl/sram/vz_sram_1p.sv"
combos=${1:+"$1$2"}; combos=${combos:-"00 01 10 11"}
rc=0
for c in $combos; do
    im=${c:0:1}; xu=${c:1:1}
    t=$(mktemp -d)
    sed -e "s#\.\./vz_topk_radix.sv\$#../vz_topk_radix.sv $sram#" \
        -e "s#-set IAW 2 vz_engine2#-set IAW 2 -set IMEM $im -set XU $xu vz_engine2#" \
        -e "s#t:vz_topk_radix\$#t:vz_topk_radix t:vz_sram_1p#" "$rtl/formal/fv_engine2.ys" > "$t/fv.ys"
    grep -q "IMEM $im -set XU $xu" "$t/fv.ys" && grep -q "t:vz_sram_1p" "$t/fv.ys" || { echo "script edit failed"; exit 2; }
    (cd "$rtl/formal" && yosys -q -l "$t/log" "$t/fv.ys" > /dev/null 2>&1)
    if grep -q "Induction step proven: SUCCESS" "$t/log"; then echo "IMEM=$im XU=$xu PROVEN"; else echo "IMEM=$im XU=$xu FAILED"; tail -5 "$t/log"; rc=1; fi
    rm -rf "$t"
done
exit $rc
