#!/bin/sh
# Synthesis resource ESTIMATES with Yosys (no place & route, no timing closure, no vendor tools):
#   generic `synth` (technology-independent cell counts) and `synth_xilinx -family xcup` (LUT/FF/BRAM/DSP mapping
#   for an UltraScale+ style fabric). Reports go to results/phase17/hdl/synth_*.txt.
set -e
cd "$(dirname "$0")"
OUT=../results/phase17/hdl
mkdir -p "$OUT" ../results/final/hdl
SRC="vz_qmv_lane.sv vz_mx_lane.sv vz_epi_lane.sv vz_fadd_pipe.sv vz_epi_prod.sv vz_epi_pipe.sv vz_tile.sv vz_noc_ring.sv vz_tile_node.sv vz_cluster.sv"
# vz_cluster (4 tiles) needs more than the 15 GB of this machine in Yosys; it is estimated as
# 4 x vz_tile_node (tile + network interface) + vz_noc_ring (N = 5), see docs/HARDWARE_DESIGN.md.
for top in vz_qmv_lane vz_tile vz_tile_node vz_noc_ring; do
    yosys -q -p "read_verilog -sv -I. $SRC; synth_xilinx -family xcup -top $top; tee -q -o $OUT/synth_xcup_$top.txt stat" \
        > "$OUT/synth_xcup_$top.log" 2>&1
    echo "$top done"
done
# on-tile fp32 epilogue (final audit): one lane's epilogue datapath, then the whole tile with EPI = 1
for top in vz_epi_lane; do
    yosys -q -p "read_verilog -sv -I. $SRC; synth_xilinx -family xcup -top $top; tee -q -o ../results/final/hdl/synth_xcup_$top.txt stat" \
        > "../results/final/hdl/synth_xcup_$top.log" 2>&1
    echo "$top done"
done
yosys -q -p "read_verilog -sv -I. vz_qmv_lane.sv vz_mx_lane.sv vz_epi_lane.sv vz_fadd_pipe.sv vz_epi_prod.sv vz_epi_pipe.sv vz_tile.sv; chparam -set EPI 1 vz_tile; synth_xilinx -family xcup -top vz_tile; tee -q -o ../results/final/hdl/synth_xcup_vz_tile_epi.txt stat" \
    > ../results/final/hdl/synth_xcup_vz_tile_epi.log 2>&1
echo "vz_tile EPI=1 done"
# H1.1: pipelined epilogue (vz_epi_pipe) vs the single-cycle one (vz_epi_lane): resources and the longest
# register-to-register path in cells (flattened, flip-flops deleted before `ltp`: LUT / CARRY4 / MUXF / DSP count 1
# each). A logic-depth ESTIMATE, not a timing result.
mkdir -p ../results/h1/hdl
for top in vz_epi_pipe vz_epi_lane; do
    yosys -q -p "read_verilog -sv -I. vz_epi_lane.sv vz_fadd_pipe.sv vz_epi_prod.sv vz_epi_pipe.sv; synth_xilinx -family xcup -top $top; tee -q -o ../results/h1/hdl/synth_xcup_$top.txt stat" \
        > "../results/h1/hdl/synth_xcup_$top.log" 2>&1
    yosys -q -p "read_verilog -sv -I. vz_epi_lane.sv vz_fadd_pipe.sv vz_epi_prod.sv vz_epi_pipe.sv; synth_xilinx -flatten -family xcup -top $top; delete t:FD* t:SRL*; tee -q -o /tmp/vz_ltp_$top.txt ltp" > /dev/null 2>&1
    grep "Longest" /tmp/vz_ltp_$top.txt > ../results/h1/hdl/ltp_regcut_$top.txt; rm -f /tmp/vz_ltp_$top.txt
    echo "$top done"
done
