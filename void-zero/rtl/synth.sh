#!/bin/sh
# Synthesis resource ESTIMATES with Yosys (no place & route, no timing closure, no vendor tools):
#   generic `synth` (technology-independent cell counts) and `synth_xilinx -family xcup` (LUT/FF/BRAM/DSP mapping
#   for an UltraScale+ style fabric). Reports go to results/phase17/hdl/synth_*.txt.
set -e
cd "$(dirname "$0")"
OUT=../results/phase17/hdl
mkdir -p "$OUT"
SRC="vz_qmv_lane.sv vz_tile.sv vz_noc_ring.sv vz_tile_node.sv vz_cluster.sv"
# vz_cluster (4 tiles) needs more than the 15 GB of this machine in Yosys; it is estimated as
# 4 x vz_tile_node (tile + network interface) + vz_noc_ring (N = 5), see docs/HARDWARE_DESIGN.md.
for top in vz_qmv_lane vz_tile vz_tile_node vz_noc_ring; do
    yosys -q -p "read_verilog -sv $SRC; synth_xilinx -family xcup -top $top; tee -q -o $OUT/synth_xcup_$top.txt stat" \
        > "$OUT/synth_xcup_$top.log" 2>&1
    echo "$top done"
done
