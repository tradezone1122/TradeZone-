// VOID ZERO RTL — QMV lane: exact integer dot product of one Q4G64 weight group with one int8 activation group.
//   codes : 32 bytes; byte j = {code[j+32], code[j]} (low nibble = code j), the VZM Q4G64 packing (tools/vz_import.py)
//   act   : 64 x int8, element k at act[8k +: 8] (activations quantised per 64-group, src/vz_qgemm.c quant_act)
//   dot   = sum_k code[k] * act[k]      (codes unsigned 0..15, act signed -127..127 -> |dot| <= 64*15*127 = 121920)
// Multiplier-free (bit-plane) form:  dot = sum_{b=0..3} 2^b * sum_k code[k][b] * act[k]  — four masked adder trees,
// no multipliers (a 4-bit x 8-bit product does not need a DSP block).
// Two pipeline stages: 4 planes x 8 partial sums of 8 masked activations, then the final weighted sum. Latency 2.
// The scale / zero-point epilogue (float) is NOT in this lane: the host applies  y += dot*s*sx + m*xs  per group.
module vz_qmv_lane (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                en,            // 0 = stall (all registers hold), H1.1
    input  logic                in_valid,
    input  logic [255:0]        codes,
    input  logic [511:0]        act,
    output logic                out_valid,
    output logic signed [31:0]  dot
);
    // code bit b of element k
    function automatic logic cbit(input logic [255:0] c, input integer k, input integer b);
        cbit = (k < 32) ? c[8*k + b] : c[8*(k-32) + 4 + b];
    endfunction

    logic signed [10:0] part [0:31];          // [plane*8 + p]: sum of 8 masked int8 (|.| <= 1016)
    logic               v1;

    integer b, p, q;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1 <= 1'b0;
            for (p = 0; p < 32; p = p + 1) part[p] <= '0;
        end else if (en) begin
            v1 <= in_valid;
            for (b = 0; b < 4; b = b + 1)
                for (p = 0; p < 8; p = p + 1) begin
                    logic signed [10:0] s;
                    s = '0;
                    for (q = 0; q < 8; q = q + 1)
                        if (cbit(codes, 8*p + q, b)) s = s + 11'($signed(act[8*(8*p + q) +: 8]));
                    part[8*b + p] <= s;
                end
        end
    end

    logic signed [13:0] plane [0:3];          // sum of 64 masked int8 (|.| <= 8128)
    always_comb
        for (int i = 0; i < 4; i++)
            plane[i] = 14'(part[8*i]) + 14'(part[8*i+1]) + 14'(part[8*i+2]) + 14'(part[8*i+3]) +
                       14'(part[8*i+4]) + 14'(part[8*i+5]) + 14'(part[8*i+6]) + 14'(part[8*i+7]);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            dot <= '0;
        end else if (en) begin
            out_valid <= v1;
            dot <= 32'(plane[0]) + (32'(plane[1]) <<< 1) + (32'(plane[2]) <<< 2) + (32'(plane[3]) <<< 3);
        end
    end
endmodule
