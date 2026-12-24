#!/bin/sh
# A-items formal (Yosys built-in SAT, k-induction): engine2 sequencer (any sub-unit behaviour), multi-outstanding DMA,
# SIMD VPU control. Results -> results/a_items/formal/formal_<name>.txt ("PROVEN" / "FAILED" / "TIMEOUT").
cd "$(dirname "$0")"
OUT=../../results/a_items/formal
mkdir -p "$OUT"
run() {   # name script
    s=$(date +%s)
    if timeout 3600 yosys -q -s "$2" > "$OUT/formal_$1.log" 2>&1; then r=PROVEN; else
        if grep -q "time out\|timed out" "$OUT/formal_$1.log"; then r=TIMEOUT; else r=FAILED; fi; fi
    echo "$1 $r $(( $(date +%s) - s ))s" | tee "$OUT/formal_$1.txt"
}
run engine2_sequencer fv_engine2.ys
run dma_mo_axi fv_dma_mo.ys
run vpu_simd_control fv_vpu_simd.ys
run vpu_simd_control_fp1 fv_vpu_simd_fp1.ys
run dma_w_axi_dw64 fv_dma_w_64.ys
run dma_w_axi_dw256 fv_dma_w_256.ys
# Q3: QMV unit (control / AXI / memory port) for the engine2 builds: OUTS / MW / WDW (template fv_qmv.ys)
for cfg in "4 1 256" "8 8 512" "4 8 512" "2 1 256"; do
    set -- $cfg
    sed "s/OUTSV/$1/; s/MWV/$2/; s/WDWV/$3/" fv_qmv.ys > fv_qmv_tmp.ys
    run "qmv_unit_outs$1_mw$2_w$3" fv_qmv_tmp.ys
done
# VZP-1: the divider multicycle option (vz_qmv_unit DIVW = 4, vzp1_top QDIVW)
sed "s/OUTSV/4/; s/MWV/1/; s/-set WDW WDWV vz_qmv_unit/-set WDW 256 -set DIVW 4 vz_qmv_unit/" fv_qmv.ys > fv_qmv_tmp.ys
run "qmv_unit_outs4_mw1_w256_divw4" fv_qmv_tmp.ys
rm -f fv_qmv_tmp.ys
# A7: MXFP4 lane, compositional over the 64 element positions (one proof per position; all must be PROVEN)
mxl() {
    s=$(date +%s); T=$(mktemp -d); ok=0; bad=""
    for el in $(seq 0 63); do
        sed "s/ELV/$el/" fv_mx_lane.ys > "$T/l.ys"
        if timeout 1300 yosys -q -s "$T/l.ys" > "$T/o.log" 2>&1; then ok=$((ok + 1)); else bad="$bad $el"; cat "$T/o.log" >> "$OUT/formal_mx_lane.log"; fi
    done
    rm -rf "$T"
    if [ -z "$bad" ]; then r=PROVEN; else r="FAILED(positions$bad)"; fi
    echo "mx_lane_64_positions $r ($ok/64) $(( $(date +%s) - s ))s" | tee "$OUT/formal_mx_lane.txt"
}
if [ "${1:-}" = "mx" ]; then : > "$OUT/formal_mx_lane.log"; mxl; exit; fi
: > "$OUT/formal_mx_lane.log"; mxl
