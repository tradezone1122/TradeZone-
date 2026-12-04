#!/bin/sh
# A6: rtl/vz_mesh_router_vc.sv properties (`ifdef FORMAL: no flit lost / duplicated, FIFO bounds, XY output port,
# VC kept end to end, edge ports never driven, only in-mesh flits forwarded) proven by k-induction at the router
# positions of a 3 x 3 mesh given as arguments "x,y" (all 9 when none). FW 10, DA 1, V 2 (the parameters of the first
# proof at (1,1)). Results -> results/a_items/formal/formal_mesh_router_vc_x<x>_y<y>.txt (PROVEN / FAILED / TIMEOUT).
cd "$(dirname "$0")"
OUT=../../results/a_items/formal
mkdir -p "$OUT"
POS=${*:-"0,0 1,0 2,0 0,1 1,1 2,1 0,2 1,2 2,2"}
for p in $POS; do
    x=${p%,*}; y=${p#*,}
    T=$(mktemp -d)
    sed "s/-set FW 12 -set DA 2/-set FW 10 -set DA 1/; s/MXV/$x/; s/MYV/$y/" fv_mesh_vc.ys > "$T/m.ys"
    s=$(date +%s)
    if timeout "${FV_TIMEOUT:-7200}" yosys -q -s "$T/m.ys" > "$OUT/formal_mesh_router_vc_x${x}_y${y}.log" 2>&1; then r=PROVEN
    elif [ $? -eq 124 ]; then r=TIMEOUT; else r=FAILED; fi
    rm -rf "$T"
    echo "mesh_router_vc_x${x}_y${y} (FW 10, DA 1, V 2, 3x3 position ($x,$y)) $r $(( $(date +%s) - s ))s" \
        | tee "$OUT/formal_mesh_router_vc_x${x}_y${y}.txt"
done
