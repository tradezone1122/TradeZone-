#!/bin/bash
# F8: vz_fmul_pipe == fp_mul, split proof (lemma A: fv_fmul_product.py, z3 integers; B-D: Yosys SAT on the abstracted
# copy). Writes ../../results/a_items/formal/formal_fp32_fmul_split.txt. MUT=1: a rounding mutation in the RTL copy.
set -u
cd "$(dirname "$0")"
O=../../results/a_items/formal
T=$(mktemp -d)
# the proof copy: the two product expressions -> free inputs pl_in / ph_in (checked: exactly 2 replacements)
python3 - "$T" <<'P'
import re, sys, os
s = open("../vz_fmul_pipe.sv").read()
a = "pl1  <= 36'({1'b1, a[22:0]}) * 36'(b[11:0]);"
b = "ph1  <= 36'({1'b1, a[22:0]}) * 36'({1'b1, b[22:12]});"
assert s.count(a) == 1 and s.count(b) == 1
s = s.replace(a, "pl1  <= pl_in;").replace(b, "ph1  <= ph_in;")
s = s.replace("    input  logic [31:0] b,\n", "    input  logic [31:0] b,\n    input  logic [35:0] pl_in,\n    input  logic [35:0] ph_in,\n", 1)
if os.environ.get("MUT"):
    m = "mr = {1'b0, m} + {24'b0, gd & (st | m[0])};"
    assert m in s
    s = s.replace(m, "mr = {1'b0, m} + {24'b0, gd & st};")
open(os.path.join(sys.argv[1], "vz_fmul_pipe_abs.sv"), "w").write(s)
P
r1=0; r2=0
s=$(date +%s)
timeout 3000 yosys -q -p "read_verilog -sv -formal -I.. fv_fmul_abs.sv $T/vz_fmul_pipe_abs.sv; hierarchy -top fv_fmul_abs; proc; async2sync; flatten; opt -fast; sat -prove-asserts -set-init-zero -seq 5 -verify -timeout 2900" > $T/b.log 2>&1 || r1=1
t1=$(( $(date +%s) - s )); s=$(date +%s)
timeout 3000 yosys -q -p "read_verilog -sv -formal -I.. fv_fmul_abs.sv; hierarchy -top fv_fmul_p; proc; flatten; opt; sat -prove-asserts -verify -timeout 2900" > $T/d.log 2>&1 || r2=1
t2=$(( $(date +%s) - s ))
python3 fv_fmul_product.py > $T/a.log 2>&1; r0=$?
res() { [ "$1" = 0 ] && echo PROVEN || echo FAILED; }
echo "lemma A (product split, no truncation; z3 integers): $(res $r0) | lemma B/C (pipeline with free partial products): $(res $r1) ${t1}s | lemma D (fp_mul_p with the product == fp_mul): $(res $r2) ${t2}s ${MUT:+| MUTATION run}"
cat $T/a.log
rm -rf "$T"
[ $r0 = 0 ] && [ $r1 = 0 ] && [ $r2 = 0 ]
