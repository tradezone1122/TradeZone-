#!/bin/bash
# Map the VOID ZERO PROCESSOR blocks onto the SkyWater sky130_fd_sc_hd standard cells with Yosys + ABC and report the
# cell area (um^2) and ABC's delay estimate. SYNTH-EST only: no placement, no wires, no STA sign-off, no SRAM macros.
# usage: synth_sky130.sh <path to sky130_fd_sc_hd__tt_025C_1v80.lib> <out dir>
# (the liberty file is not part of this repository: it is distributed with the SkyWater PDK / OpenROAD-flow-scripts,
#  Apache-2.0)
set -e
LIB=$1; OUT=$2; mkdir -p "$OUT"
HW=$(cd "$(dirname "$0")/.." && pwd); RTL=$(cd "$HW/../../rtl" && pwd)
run() {  # name top period_ps files...
    local name=$1 top=$2 per=$3; shift 3
    local rd=""; for f in "$@"; do rd="$rd read_verilog -sv -DSYNTHESIS $f;"; done
    yosys -q -l "$OUT/$name.log" -p "$rd hierarchy -top $top $PARAMS; synth -top $top -flatten; dfflibmap -liberty $LIB; \
        abc -D $per -liberty $LIB; opt_clean; stat -liberty $LIB" > /dev/null
    local area=$(grep -E "Chip area" "$OUT/$name.log" | tail -1 | awk '{print $NF}')
    local cells=$(grep -E "Number of cells:" "$OUT/$name.log" | tail -1 | awk '{print $NF}')
    local ff=$(grep -E "sky130_fd_sc_hd__(df|ed|sdf)" "$OUT/$name.log" | awk '{s+=$NF} END {print s+0}')
    local dly=$(grep -E "Delay =" "$OUT/$name.log" | tail -1 | sed -E 's/.*Delay = *([0-9.]+).*/\1/')
    echo "$name area_um2=$area cells=$cells flipflops=$ff abc_delay_ps=${dly:-na}"
}
if [ "${ONLY_UNITS:-0}" != 1 ]; then
PARAMS=""
run rv32_core vz_rv32_core 5000 "$HW/rtl/vz_rv32_core.sv"
run sysctl vz_sysctl 5000 "$HW/rtl/vz_soc_small.sv"
run irq_ctrl vz_irq_ctrl 5000 "$HW/rtl/vz_soc_small.sv"
run axil_m vz_soc_axil_m 5000 "$HW/rtl/vz_soc_small.sv"
run mesh_host_axil vz_mesh_host_axil 5000 "$RTL/vz_mesh_host_axil.sv"
PARAMS="-chparam X 3 -chparam Y 3 -chparam MX 1 -chparam MY 1"
run mesh_router_vc vz_mesh_router_vc 5000 "$RTL/vz_mesh_router_vc.sv"
fi
# existing compute units at the small test size used by rtl/synth_a.sh (their buffers become flip-flops at this size)
if [ "${WITH_UNITS:-0}" = 1 ]; then
    rd=""; for f in vz_qmv_lane.sv vz_mx_lane.sv vz_epi_lane.sv vz_epi_pipe.sv vz_epi_prod.sv vz_fadd_pipe.sv vz_tile.sv vz_qmv_unit.sv; do
        rd="$rd read_verilog -sv -DSYNTHESIS -I$RTL $RTL/$f;"; done
    yosys -q -l "$OUT/qmv_unit_l2.log" -p "$rd chparam -set LANES 2 -set BANK_AW 8 vz_qmv_unit; hierarchy -top vz_qmv_unit; \
        synth -top vz_qmv_unit -flatten; dfflibmap -liberty $LIB; abc -D 5000 -liberty $LIB; opt_clean; stat -liberty $LIB" > /dev/null
    echo "qmv_unit_l2 area_um2=$(grep 'Chip area' $OUT/qmv_unit_l2.log | tail -1 | awk '{print $NF}')"
    yosys -q -l "$OUT/vpu_simd_l2.log" -p "read_verilog -sv -DSYNTHESIS -I$RTL $RTL/vz_vpu_simd.sv; chparam -set L 2 -set AW 8 -set DMAX 16 vz_vpu_simd; \
        hierarchy -top vz_vpu_simd; synth -top vz_vpu_simd -flatten; dfflibmap -liberty $LIB; abc -D 5000 -liberty $LIB; opt_clean; stat -liberty $LIB" > /dev/null
    echo "vpu_simd_l2 area_um2=$(grep 'Chip area' $OUT/vpu_simd_l2.log | tail -1 | awk '{print $NF}')"
fi
