// VOID ZERO RTL — H2 Q8 lane: exact integer dot product of one Q8G64 weight group with one int8 activation group.
//   codes : 64 x u8 (VZM Q8G64, code = q + 128, element k at codes[8k +: 8]; tools/vz_import.py quant_q8)
//   act   : 64 x int8 (activations quantised per 64-group exactly like the Q4 path, src/vz_qgemm.c quant_act)
//   dot   = sum_k code[k] * act[k]     (codes 0..255, act -128..127 -> |dot| <= 64*255*128 = 2 088 960 < 2^22)
// Same interface, latency (2) and epilogue contract as vz_qmv_lane (y += dot*s*sx + m*xs per group), so a tile can
// instantiate either lane. Multiplier-free bit-plane form: dot = sum_{b=0..7} 2^b * sum_k code[k][b] * act[k]
// — eight masked adder trees (Q4 has four), partial sums of 8 elements in the first stage.
module vz_q8_lane (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                en,
    input  logic                in_valid,
    input  logic [511:0]        codes,
    input  logic [511:0]        act,
    output logic                out_valid,
    output logic signed [31:0]  dot
);
    logic signed [10:0] part [0:63];          // [plane*8 + p]: sum of 8 masked int8 (|.| <= 1024)
    logic               v1;
    integer b, p, q;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1 <= 1'b0;
            for (p = 0; p < 64; p = p + 1) part[p] <= '0;
        end else if (en) begin
            v1 <= in_valid;
            for (b = 0; b < 8; b = b + 1)
                for (p = 0; p < 8; p = p + 1) begin
                    logic signed [10:0] s;
                    s = '0;
                    for (q = 0; q < 8; q = q + 1)
                        if (codes[8*(8*p + q) + b]) s = s + 11'($signed(act[8*(8*p + q) +: 8]));
                    part[8*b + p] <= s;
                end
        end
    end
    logic signed [13:0] plane [0:7];          // sum of 64 masked int8 (|.| <= 8192)
    always_comb
        for (int i = 0; i < 8; i++)
            plane[i] = 14'(part[8*i]) + 14'(part[8*i+1]) + 14'(part[8*i+2]) + 14'(part[8*i+3]) +
                       14'(part[8*i+4]) + 14'(part[8*i+5]) + 14'(part[8*i+6]) + 14'(part[8*i+7]);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            dot <= '0;
        end else if (en) begin
            out_valid <= v1;
            dot <= 32'(plane[0]) + (32'(plane[1]) <<< 1) + (32'(plane[2]) <<< 2) + (32'(plane[3]) <<< 3) +
                   (32'(plane[4]) <<< 4) + (32'(plane[5]) <<< 5) + (32'(plane[6]) <<< 6) + (32'(plane[7]) <<< 7);
        end
    end
endmodule
