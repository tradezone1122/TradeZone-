#!/bin/sh
# VOID ZERO PROCESSOR memory-area study: SYNTH-EST with Yosys + ABC on the IHP SG13G2 130 nm standard cells
# (sg13g2_stdcell_typ_1p20V_25C.lib, IHP-Open-PDK, Apache-2.0; not included in this repository).
# Cell area only: no placement, no wires, no utilisation factor, no timing sign-off. Hierarchy is KEPT so each module's
# area is reported. SRAM macros (RM_IHPSG13_1P_*) are blackboxes: their area is NOT in these numbers (it comes from the
# published LEF sizes, tools/area_budget.py).
# usage: synth_ihp.sh <stdcell .lib> <out dir> <job...>   jobs: inv qmv0 qmv1 qmv1b6 qmv2 cpu eng engaxi bridge rom ecc mbist
# rom needs ROMV=<vz_boot_rom.v from tools/make_boot_rom.py>
set -e
LIB=$1; OUT=$2; shift 2
HW=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$HW/../../rtl" && pwd)
mkdir -p "$OUT"
QSRC="$R/vz_qmv_lane.sv $R/vz_mx_lane.sv $R/vz_epi_lane.sv $R/vz_epi_pipe.sv $R/vz_epi_prod.sv $R/vz_fadd_pipe.sv $R/vz_tile.sv $R/vz_qmv_unit.sv $HW/rtl/sram/vz_sram_1p.sv"
BB="read_verilog -lib $HW/rtl/sram/ihp_sram_blackbox.v;"
QP="-set LANES 2 -set BANK_AW 8"
ESRC="$(sed "s#^#$R/#" "$R/../fpga/sources_engine2.f" 2>/dev/null | grep -v qmv | tr '\n' ' ')"
MAP="dfflibmap -liberty $LIB; abc -liberty $LIB; opt_clean; tee -o OUTF stat -liberty $LIB"
syn() {   # name top "read cmds" "chparam"
    m=$(echo "$MAP" | sed "s#OUTF#$OUT/$1.stat#")
    ( ulimit -v 9000000; timeout 7200 yosys -q -l "$OUT/$1.log" -p "$3 $4 synth -top $2; $m" ) > /dev/null 2>&1 \
        && echo "$1 done" || echo "$1 FAILED (see $OUT/$1.log)"
}
for j in "$@"; do case $j in
  inv)   # memory inventory before mapping (tool view of every memory array and flip-flop bit)
    yosys -q -p "read_verilog -sv -I$R $QSRC; $BB chparam $QP vz_qmv_unit; hierarchy -top vz_qmv_unit; proc; flatten; opt; memory -nomap; opt_clean; write_json $OUT/inv_qmv.json" \
        && echo "inv done";;
  qmv0)  syn qmv_mem0 vz_qmv_unit "read_verilog -sv -I$R $QSRC; $BB" "chparam $QP -set MEM 0 vz_qmv_unit;";;
  qmv1)  syn qmv_mem1 vz_qmv_unit "read_verilog -sv -I$R $QSRC; $BB" "chparam $QP -set MEM 1 vz_qmv_unit;";;
  qmv1b6) syn qmv_mem1_ba6 vz_qmv_unit "read_verilog -sv -I$R $QSRC; $BB" "chparam -set LANES 2 -set BANK_AW 6 -set MEM 1 vz_qmv_unit;";;
  qmv2)  syn qmv_mem2 vz_qmv_unit "read_verilog -sv -I$R $QSRC; $BB" "chparam $QP -set MEM 2 vz_qmv_unit;";;
  cpu)   for t in vz_rv32_core:vz_rv32_core.sv vz_sysctl:vz_soc_small.sv vz_irq_ctrl:vz_soc_small.sv vz_soc_axil_m:vz_soc_small.sv; do
             syn ${t%%:*} ${t%%:*} "read_verilog -sv $HW/rtl/${t#*:};" ""; done;;
  bridge) syn mesh_host_axil vz_mesh_host_axil "read_verilog -sv -I$R $R/vz_mesh_host_axil.sv;" "chparam -set X 2 -set Y 2 vz_mesh_host_axil;";;
  eng)   # engine2 at the small size with the QMV unit as a blackbox (QMV is studied separately above)
    syn engine2_noqmv vz_engine2 "read_verilog -sv -I$R $ESRC; read_verilog -sv -lib -I$R $R/vz_qmv_unit.sv;" \
        "chparam -set L 2 -set AW 8 -set DMAX 16 -set IAW 6 -set DDW 256 vz_engine2;";;
  engaxi) # the AXI4-Lite board wrapper around engine2 (host registers), QMV unit as a blackbox
    syn engine2_axi_noqmv vz_engine2_axi "read_verilog -sv -I$R $ESRC; read_verilog -sv -lib -I$R $R/vz_qmv_unit.sv;" \
        "chparam -set L 2 -set AW 8 -set DMAX 16 -set IAW 6 -set DDW 256 vz_engine2_axi;";;
  rom)   syn boot_rom vz_boot_rom "read_verilog $ROMV;" "";;
  ecc)   syn ecc_enc vz_ecc_enc "read_verilog -sv -I$R $R/vz_ecc_secded.sv;" "chparam -set K 32 vz_ecc_enc;"
         syn ecc_dec vz_ecc_dec "read_verilog -sv -I$R $R/vz_ecc_secded.sv;" "chparam -set K 32 vz_ecc_dec;";;
  mbist) syn mbist vz_mbist "read_verilog -sv -I$R $R/vz_mbist.sv;" "chparam -set AW 11 -set DW 64 vz_mbist;";;
esac; done
