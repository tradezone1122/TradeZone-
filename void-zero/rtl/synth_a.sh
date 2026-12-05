#!/bin/sh
# A-items: Yosys resource ESTIMATES (synth_xilinx -family xcup; no place & route, no timing, no vendor tools).
# Small parameters where the full design does not fit this machine's memory limit (stated in each report name).
# Reports -> results/a_items/hdl/synth_xcup_<name>.txt ; an over-limit or failed run is reported FAILED, never hidden.
cd "$(dirname "$0")"
ulimit -v 6000000
OUT=../results/a_items/hdl
mkdir -p "$OUT"
syn() {  # name top "sources" "chparam"
    timeout 3600 yosys -q -p "read_verilog -sv -I. $3; $4 synth_xilinx -family xcup -top $2; tee -q -o $OUT/synth_xcup_$1.txt stat" \
        > "$OUT/synth_xcup_$1.log" 2>&1 && echo "$1 done" || echo "$1 FAILED (see $OUT/synth_xcup_$1.log)"
}
syn vz_fmt_dec vz_fmt_dec "vz_fmt_dec.sv" ""
syn vz_fmul_pipe vz_fmul_pipe "vz_fmul_pipe.sv" ""
syn vz_dma_mo_outs4 vz_dma_mo "vz_dma_mo.sv" ""
syn vz_qmv_unit_l2 vz_qmv_unit "vz_qmv_lane.sv vz_mx_lane.sv vz_epi_lane.sv vz_epi_pipe.sv vz_epi_prod.sv vz_fadd_pipe.sv vz_tile.sv vz_qmv_unit.sv" "chparam -set LANES 2 -set BANK_AW 8 vz_qmv_unit;"
syn vz_vpu_simd_l2 vz_vpu_simd "vz_vpu_simd.sv" "chparam -set L 2 -set AW 8 -set DMAX 16 vz_vpu_simd;"
syn vz_mx_lane vz_mx_lane "vz_mx_lane.sv" ""
syn vz_mesh_vc_2x2 vz_mesh_vc "vz_mesh_router_vc.sv vz_mesh_vc.sv" "chparam -set X 2 -set Y 2 vz_mesh_vc;"
# Chief-Architect phase (2026-12-04): the new build options, same small sizes as above for comparison
syn vz_qmv_unit_l2_w512_mw8 vz_qmv_unit "vz_qmv_lane.sv vz_mx_lane.sv vz_epi_lane.sv vz_epi_pipe.sv vz_epi_prod.sv vz_fadd_pipe.sv vz_tile.sv vz_qmv_unit.sv" "chparam -set LANES 2 -set BANK_AW 8 -set WDW 512 -set MW 8 -set OUTS 8 vz_qmv_unit;"
syn vz_vpu_simd_l2_fp1 vz_vpu_simd "vz_fmul_pipe.sv vz_vpu_simd.sv" "chparam -set L 2 -set AW 8 -set DMAX 16 -set FP 1 vz_vpu_simd;"
syn vz_moe_fsig0 vz_moe "vz_moe.sv" "chparam -set MAXE 1024 -set FSIG 0 vz_moe;"
syn vz_moe_fsig1 vz_moe "vz_moe.sv" "chparam -set MAXE 1024 -set FSIG 1 vz_moe;"
# Q2 / Q4 (2026-12-04, later): the wide DMA and the engine2 board wrapper (small engine: L 2, AW 10, small buffers)
syn vz_dma_w_256 vz_dma_w "vz_dma_w.sv" "chparam -set DW 256 -set OUTS 8 -set MAXB 16 -set LAW 16 vz_dma_w;"
syn vz_engine2_axi_small vz_engine2_axi "$(tr '\n' ' ' < ../fpga/sources_engine2.f)" "chparam -set L 2 -set AW 10 -set DMAX 16 -set IAW 6 -set QACT_AW 3 -set DDW 256 vz_engine2_axi;"
# 2026-12-05: streaming (barrier-free) EP dispatch queue (N 4, depth 8, MAXPEND 4)
syn vz_ep_dispatch vz_ep_dispatch "vz_ep_dispatch.sv" ""
