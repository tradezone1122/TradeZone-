// VOID ZERO RTL — H2 FP32 lane: fp32 dot product of an F32 weight row with an fp32 activation vector, NE elements per
// cycle (for F32 tensors: norms' neighbours, routers, the Kimi F32 router / bias path, small heads).
// Stream: in_valid with wv / xv (NE fp32 each, element e at [32e +: 32]), first marks the first beat of a row, last the
// final beat; y is valid (out_valid) for one cycle after the last beat has passed the pipeline.
// Fixed, documented summation order (bit-exact model: tools/vz_vpu.py fp32_lane_ref):
//   beat sum  t = (p0 + p1) + (p2 + p3)      (NE = 4; pairwise tree, p_e = w_e * x_e)
//   row       acc = t_0;  acc = acc + t_j  for j = 1..beats-1
// fp32 semantics of rtl/vz_fp32.svh (RNE, flush-to-zero). Stage 1: NE multipliers; stage 2: tree + accumulate.
// Throughput NE MACs per cycle; latency 2. HDL simulation only — single-cycle fp ops, no frequency claimed.
module vz_fp32_lane #(
    parameter int NE = 4
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 en,
    input  logic                 in_valid,
    input  logic                 first,
    input  logic                 last,
    input  logic [32*NE-1:0]     wv,
    input  logic [32*NE-1:0]     xv,
    output logic                 out_valid,
    output logic [31:0]          y
);
`include "vz_fp32.svh"
    logic [31:0] p [0:NE-1];
    logic        v1, f1, l1;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1 <= 1'b0; f1 <= 1'b0; l1 <= 1'b0;
            for (int e = 0; e < NE; e++) p[e] <= '0;
        end else if (en) begin
            v1 <= in_valid; f1 <= first; l1 <= last;
            for (int e = 0; e < NE; e++) p[e] <= fp_mul(wv[32*e +: 32], xv[32*e +: 32]);
        end
    end
    // pairwise tree over NE (power of two) products
    logic [31:0] t;
    always_comb begin
        logic [31:0] lv [0:NE-1];
        for (int e = 0; e < NE; e++) lv[e] = p[e];
        for (int lvl = 0; lvl < $clog2(NE); lvl++)
            for (int e = 0; e < NE / 2; e++)
                if (e < (NE >> (lvl + 1))) lv[e] = fp_add(lv[2*e], lv[2*e+1]);
        t = lv[0];
    end
    logic [31:0] acc;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc <= '0; out_valid <= 1'b0; y <= '0;
        end else if (en) begin
            out_valid <= 1'b0;
            if (v1) begin
                acc <= f1 ? t : fp_add(acc, t);
                if (l1) begin
                    out_valid <= 1'b1;
                    y <= f1 ? t : fp_add(acc, t);
                end
            end
        end
    end
endmodule
