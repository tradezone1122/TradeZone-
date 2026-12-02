// VOID ZERO RTL (H1.1) — 3-stage pipelined binary32 adder with a bypass path (rtl/vz_fp32.svh fpa_s1/s2/s3).
//   sum (3 enabled cycles later) = use_sum ? fp_add(opa, opb) : byp            (bit-identical to fp_add)
// en = 0 freezes every register (stall). No reset is needed on the data path: validity is tracked by the caller.
module vz_fadd_pipe (
    input  logic        clk,
    input  logic        en,
    input  logic [31:0] opa,
    input  logic [31:0] opb,
    input  logic        use_sum,
    input  logic [31:0] byp,
    output logic [31:0] sum
);
    `include "vz_fp32.svh"
    logic [61:0] p1;
    logic [74:0] p2;
    logic [31:0] b1, b2;
    logic        u1, u2;
    always_ff @(posedge clk)
        if (en) begin
            p1 <= fpa_s1(opa, opb);  u1 <= use_sum; b1 <= byp;          // S1: align
            p2 <= fpa_s2(p1);    u2 <= u1;      b2 <= b1;           // S2: add / subtract
            sum <= u2 ? fpa_s3(p2) : b2;                              // S3: normalise, round, select
        end
endmodule
