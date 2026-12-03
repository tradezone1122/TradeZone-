// VOID ZERO RTL — A7: MXFP4 (OCP MX v1.0, E2M1 elements, block 32) lane for the QMV path.
//   codes : 32 bytes in the lane layout of the Q4 lanes: byte j = {code[j+32], code[j]} -> MX block 0 = low nibbles
//           (k 0..31), MX block 1 = high nibbles (k 32..63); one 64-element group = two MX blocks, own E8M0 scales.
//           (VZM's MXFP4 tensors pack adjacent pairs per byte; a weight-image builder must repack — not written yet.)
//   act   : 64 x int8 (the same quantised activations as the Q4 / Q8 lanes)
//   dot_lo = sum_{k<32}  v[k] * act[k],  dot_hi = sum_{k>=32} v[k] * act[k],  v = 2 * e2m1(code) in -12 .. 12 (exact
//           integer: e2m1 values are multiples of 0.5). The fp32 decode of one element is rtl/vz_fmt_dec.sv fmt 3; this
//           lane uses the integer form so the int8 MAC structure is reused: y_block = dot * 2^(e - 128) * sx.
// Multiplier-free, as rtl/vz_qmv_lane.sv: v is decoded to 5-bit two's complement and summed by bit plane
// (planes 0..3 weight +2^b, plane 4 weight -16). Two pipeline stages (latency 2), stall input `en`.
// |dot_lo|, |dot_hi| <= 32 * 12 * 127 = 48768.
// NOT yet wired: the epilogue for two E8M0 scales per group (rtl/vz_epi_lane.sv takes one f16 scale / min). Note: the CPU
// kernel VZ_DT_MXFP4 uses fp32 activations, this lane int8 ones — see docs/VOID_ZERO_REMAINING_WORK.md R1 / D2. Tests: tests/test_rtl_mx_lane.py (HDL-SIM), rtl/formal/fv_mx_lane.ys (formal).
module vz_mx_lane (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                en,
    input  logic                in_valid,
    input  logic [255:0]        codes,
    input  logic [511:0]        act,
    output logic                out_valid,
    output logic signed [31:0]  dot_lo,
    output logic signed [31:0]  dot_hi
);
    function automatic logic [4:0] dec(input logic [3:0] c);       // 2 * e2m1, 5-bit two's complement
        logic [4:0] m;
        unique case (c[2:0])
            3'd0: m = 5'd0;  3'd1: m = 5'd1;  3'd2: m = 5'd2;  3'd3: m = 5'd3;
            3'd4: m = 5'd4;  3'd5: m = 5'd6;  3'd6: m = 5'd8;  default: m = 5'd12;
        endcase
        dec = c[3] ? 5'(-m) : m;
    endfunction

    logic [4:0] v [0:63];
    always_comb
        for (int k = 0; k < 64; k++) v[k] = dec((k < 32) ? codes[8*k +: 4] : codes[8*(k-32) + 4 +: 4]);

    logic signed [10:0] part [0:39];           // [half*20 + plane*4 + p]: sum of 8 masked int8
    logic               v1;
    integer h, b, p, q;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1 <= 1'b0;
            for (p = 0; p < 40; p = p + 1) part[p] <= '0;
        end else if (en) begin
            v1 <= in_valid;
            for (h = 0; h < 2; h = h + 1)
                for (b = 0; b < 5; b = b + 1)
                    for (p = 0; p < 4; p = p + 1) begin
                        logic signed [10:0] s;
                        s = '0;
                        for (q = 0; q < 8; q = q + 1)
                            if (v[32*h + 8*p + q][b]) s = s + 11'($signed(act[8*(32*h + 8*p + q) +: 8]));
                        part[20*h + 4*b + p] <= s;
                    end
        end
    end

    logic signed [12:0] plane [0:9];           // [half*5 + plane]: sum of 32 masked int8 (|.| <= 4096)
    always_comb
        for (int i = 0; i < 10; i++)
            plane[i] = 13'(part[4*i]) + 13'(part[4*i+1]) + 13'(part[4*i+2]) + 13'(part[4*i+3]);

    function automatic logic signed [31:0] wsum(input integer hh);
        wsum = 32'(plane[5*hh]) + (32'(plane[5*hh+1]) <<< 1) + (32'(plane[5*hh+2]) <<< 2) +
               (32'(plane[5*hh+3]) <<< 3) - (32'(plane[5*hh+4]) <<< 4);
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0; dot_lo <= '0; dot_hi <= '0;
        end else if (en) begin
            out_valid <= v1; dot_lo <= wsum(0); dot_hi <= wsum(1);
        end
    end
endmodule
