#!/bin/sh
# FINAL PRE-HARDWARE: QMV unit formal (rtl/formal/fv_qmv.ys template) after the MXFP4 change (rtl/vz_qmv_unit.sv MXF,
# new MXF assertions): MXF = 0 and MXF = 1 builds, OUTS 4 / 2 (MW 1, WDW 256) and OUTS 4 MW 8 WDW 512.
# Results -> results/a_items/formal/formal_qmv_unit_mxf<MXF>_outs<O>_mw<MW>_w<W>.txt (PROVEN / FAILED / TIMEOUT).
# The earlier OUTS 8 result (TIMEOUT, base cases only) is not re-run here.
cd "$(dirname "$0")"
OUT=../../results/a_items/formal
mkdir -p "$OUT"
for cfg in "0 4 1 256" "1 4 1 256" "0 2 1 256" "1 2 1 256" "0 4 8 512" "1 4 8 512"; do
    set -- $cfg
    n="qmv_unit_mxf$1_outs$2_mw$3_w$4"
    sed "s/OUTSV/$2/; s/MWV/$3/; s/WDWV/$4/; s/-set WDW $4 vz_qmv_unit/-set WDW $4 -set MXF $1 vz_qmv_unit/" fv_qmv.ys > fv_qmv_mxf_tmp.ys
    grep -q "MXF $1" fv_qmv_mxf_tmp.ys || { echo "template substitution failed"; exit 1; }
    s=$(date +%s)
    if timeout 3600 yosys -q -s fv_qmv_mxf_tmp.ys > "$OUT/formal_$n.log" 2>&1; then r=PROVEN; else
        if grep -q "time out\|timed out" "$OUT/formal_$n.log"; then r=TIMEOUT; else r=FAILED; fi; fi
    echo "$n $r $(( $(date +%s) - s ))s" | tee "$OUT/formal_$n.txt"
done
rm -f fv_qmv_mxf_tmp.ys
