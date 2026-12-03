#!/bin/sh
# H9: formal proofs with Yosys' built-in SAT solver (sat -tempinduct: base case from reset + k-induction).
# Results -> results/h9/formal_<name>.txt ("PROVEN" / "FAILED" / "TIMEOUT").
# Usage: rtl/formal/run_formal.sh [lanes | lanes-only]   (lanes: 64 elements x 2 lanes, ~30 s each)
#        resume a lane run: FV_TOPS="fv_q8_lane" FV_EL_FROM=40 rtl/formal/run_formal.sh lanes-only
cd "$(dirname "$0")"
OUT=../../results/h9
mkdir -p "$OUT"
run() {   # name script
    if timeout 1500 yosys -q -s "$2" > "$OUT/formal_$1.log" 2>&1; then r=PROVEN; else
        if grep -q "time out\|timed out" "$OUT/formal_$1.log"; then r=TIMEOUT; else r=FAILED; fi; fi
    echo "$1 $r" | tee "$OUT/formal_$1.txt"
}
T=$(mktemp -d)
if [ "$1" != "lanes-only" ]; then
for c in "0 0" "1 1" "2 2" "2 0" "0 2" "1 0"; do
    set -- $c
    sed "s/MXV/$1/; s/MYV/$2/" fv_mesh.ys > "$T/m$1$2.ys"
    run "mesh_router_x$1_y$2" "$T/m$1$2.ys"
done
run dma_axi fv_dma.ys
fi
if [ "$1" = "lanes" ] || [ "$1" = "lanes-only" ]; then
    for top in ${FV_TOPS:-fv_q4_lane fv_q8_lane}; do
        for el in $(seq ${FV_EL_FROM:-0} 63); do
            sed "s/ELV/$el/; s/TOPV/$top/g" fv_lane.ys > "$T/l.ys"
            run "${top}_el$el" "$T/l.ys"
        done
    done
fi
rm -rf "$T"
