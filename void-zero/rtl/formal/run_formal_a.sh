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
