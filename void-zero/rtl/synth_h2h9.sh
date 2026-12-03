#!/bin/sh
# H2-H9: Yosys resource ESTIMATES (synth_xilinx -family xcup; no place & route, no timing closure, no vendor tools).
# Reports -> results/h2_h9/hdl/synth_xcup_<top>.txt
cd "$(dirname "$0")"
ulimit -v 6000000            # 6 GB: this machine has 15 GB and other jobs; an over-limit run is reported FAILED (memory)
OUT=../results/h2_h9/hdl
mkdir -p "$OUT"
syn() {  # top "sources" "chparam"
    yosys -q -p "read_verilog -sv -I. $2; $3 synth_xilinx -family xcup -top $1; tee -q -o $OUT/synth_xcup_$1.txt stat" \
        > "$OUT/synth_xcup_$1.log" 2>&1 && echo "$1 done" || echo "$1 FAILED"
}
[ "$1" = "rest" ] || syn vz_q8_lane "vz_q8_lane.sv" ""
[ "$1" = "rest" ] || syn vz_fp32_lane "vz_fp32_lane.sv" ""
syn vz_dma "vz_dma.sv" ""
syn vz_mesh_router "vz_mesh_router.sv" "chparam -set MX 1 -set MY 1 vz_mesh_router;"
syn vz_vpu "vz_vpu.sv" "chparam -set AW 10 vz_vpu;"
syn vz_engine "vz_engine.sv vz_vpu.sv vz_attn.sv vz_moe.sv" "chparam -set AW 10 -set IAW 6 vz_engine;"
