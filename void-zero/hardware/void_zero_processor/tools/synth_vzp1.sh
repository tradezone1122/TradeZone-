#!/bin/bash
# VZP-1 whole-chip-core synthesis (SYNTH-EST): Yosys + ABC on IHP SG13G2 standard cells (typ 1.20 V 25 C liberty,
# IHP-Open-PDK, Apache-2.0, not in this repository). Flattened netlist of vzp1_top for OpenROAD; the SRAM macros
# (RM_IHPSG13_1P_*) stay blackboxes (instances kept, area from their LEF). Boot ROM = logic, contents from vzp1_rom.hex
# (written by tools/vzp1_sim.py build_firmware into <out>).
# usage: synth_vzp1.sh <stdcell .lib> <out dir>      outputs: <out>/vzp1_top.v  vzp1_top.stat  synth.log
set -e
LIB=$(realpath "$1"); OUT=$(mkdir -p "$2" && cd "$2" && pwd)
HW=$(cd "$(dirname "$0")/.." && pwd); ROOT=$(cd "$HW/../.." && pwd)
[ -f "$OUT/vzp1_rom.hex" ] || python3 -c "import sys; sys.path.insert(0, '$ROOT/tools'); import vzp1_sim as S, shutil; \
h, _, _ = S.build_firmware('$OUT'); shutil.copy(h, '$OUT/vzp1_rom.hex')"
SRCS=$(python3 "$ROOT/tools/vzp1_srcs.py" --synth | tr '\n' ' ')
cd "$OUT"
( ulimit -v 12000000; timeout 14400 yosys -l synth.log -p "
read_verilog -sv -DSYNTHESIS -I$ROOT/rtl $SRCS
read_verilog -lib $HW/rtl/sram/ihp_sram_blackbox.v
hierarchy -check -top vzp1_top
synth -flatten -top vzp1_top
write_rtlil generic.il
dfflibmap -liberty $LIB
abc -liberty $LIB
opt_clean -purge
hilomap -hicell sg13g2_tiehi L_HI -locell sg13g2_tielo L_LO
setundef -zero
splitnets -ports
opt_clean
tee -o vzp1_top.stat stat -liberty $LIB
write_verilog -noattr -noexpr vzp1_top.v" ) > /dev/null 2>&1 && echo "synth done" || { echo "synth FAILED"; tail -20 synth.log; exit 1; }
