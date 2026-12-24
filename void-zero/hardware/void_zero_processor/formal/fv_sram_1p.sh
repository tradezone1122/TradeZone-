#!/bin/sh
# bounded proof (BMC, both memories start equal = zero) of rtl/sram/vz_sram_1p.sv for three shapes:
#   128 x 72 with 64-deep macros: 2 macros stacked in depth x 2 in width (56 unused padding bits)
#   32 x 40 with the default macros: one 64 x 64 macro, address zero-extended, 24 padding bits
#   2 x 576 (tile activation + meta shape at tiny depth): 9 macros side by side
cd "$(dirname "$0")"
H=..; STEPS=${STEPS:-10}
for cfg in "128 72 64" "32 40 2048" "2 576 2048"; do
    set -- $cfg
    yosys -q -p "read_verilog -sv -formal -DFORMAL $H/rtl/sram/ihp_sram_models.sv $H/rtl/sram/vz_sram_1p.sv fv_sram_1p.sv;
        chparam -set DEPTH $1 -set WIDTH $2 -set MAXMD $3 fv_sram_1p; hierarchy -top fv_sram_1p; proc; flatten; opt -fast;
        memory -nomap; memory_map; opt -fast; setundef -anyseq -undriven;
        sat -prove-asserts -set-init-zero -seq $STEPS -timeout 3000 -verify -show-ports" > /tmp/fv_sram_$1_$2.log 2>&1 \
        && echo "PASS depth=$1 width=$2 maxmd=$3 steps=$STEPS" || { echo "FAIL depth=$1 width=$2 maxmd=$3"; tail -30 /tmp/fv_sram_$1_$2.log; }
done
