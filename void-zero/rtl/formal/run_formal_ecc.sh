#!/bin/sh
# A9 / F8 formal (Yosys SAT): SECDED codec rtl/vz_ecc_secded.sv for K = 8 / 32 / 64 (/ 256: TIMEOUT at 1700 s), every data
# word and every one / two bit error (fv_ecc.sv); fp32 pipelines == reference functions (fv_fp32.sv).
# Writes results/a_items/formal/formal_*.txt: "PROVEN" / "FAILED" / "TIMEOUT".
cd "$(dirname "$0")"
OUT=../../results/a_items/formal
run() {   # name script limit
    s=$(date +%s)
    timeout "$3" yosys -q -s "$2" > "$OUT/formal_$1.log" 2>&1; rc=$?
    if [ $rc = 0 ]; then r=PROVEN; elif [ $rc = 124 ]; then r=TIMEOUT; else r=FAILED; fi
    echo "$1 $r $(( $(date +%s) - s ))s" | tee "$OUT/formal_$1.txt"
}
for K in ${ECC_K:-8 32 64}; do
    printf 'read_verilog -sv -formal -I.. -DFORMAL ../vz_ecc_secded.sv fv_ecc.sv\nchparam -set K %s fv_ecc\nhierarchy -top fv_ecc\nproc\nflatten\nopt -fast\nsat -prove-asserts -set-assumes -verify -timeout 1800\n' "$K" > fv_ecc_k.tmp.ys
    run "ecc_k$K" fv_ecc_k.tmp.ys 1900
done
rm -f fv_ecc_k.tmp.ys
run fp32_fadd_split fv_fadd_split.ys 3300
run fp32_fmul_pipe fv_fmul_pipe.ys 3300
