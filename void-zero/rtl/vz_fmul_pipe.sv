// VOID ZERO RTL — A-item: 3-stage pipelined binary32 multiplier, bit-identical to fp_mul (rtl/vz_fp32.svh: FTZ inputs,
// RNE, overflow -> inf, underflow -> signed zero, inf / NaN input -> 7FC00000).
//   S1: two 24x12 partial products (DSP-sized) + exponent sum + special-case class
//   S2: partial-product sum (48 bits)
//   S3: normalise, round, overflow / underflow, select
// en = 0 freezes every register (stall); vin / vout track validity. Test: tests/test_rtl_fmul.py (HDL-SIM).
module vz_fmul_pipe (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        en,
    input  logic        vin,
    input  logic [31:0] a,
    input  logic [31:0] b,
    output logic        vout,
    output logic [31:0] y
);
    // ---- S1
    logic [35:0] pl1, ph1;                 // {1,a} x b[11:0],  {1,a} x {1,b[22:12]}
    logic signed [10:0] e1, e2;
    logic        s1, s2, nan1, nan2, z1, z2, v1, v2;
    logic [47:0] p2;
    // ---- S3 (combinational on the S2 registers)
    logic [23:0] m;
    logic [24:0] mr;
    logic        gd, st;
    logic signed [10:0] e;
    logic [31:0] r;
    always_comb begin
        if (p2[47]) begin m = p2[47:24]; gd = p2[23]; st = |p2[22:0]; e = e2 + 11'sd1; end
        else        begin m = p2[46:23]; gd = p2[22]; st = |p2[21:0]; e = e2; end
        mr = {1'b0, m} + {24'b0, gd & (st | m[0])};
        if (mr[24]) begin mr = mr >> 1; e = e + 11'sd1; end
        if (nan2)               r = 32'h7FC00000;
        else if (z2)            r = {s2, 31'b0};
        else if (e >= 11'sd255) r = {s2, 8'hFF, 23'b0};
        else if (e <= 11'sd0)   r = {s2, 31'b0};
        else                    r = {s2, 8'(e), mr[22:0]};
    end
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin v1 <= 1'b0; v2 <= 1'b0; vout <= 1'b0; end
        else if (en) begin
            // S1
            pl1  <= 36'({1'b1, a[22:0]}) * 36'(b[11:0]);
            ph1  <= 36'({1'b1, a[22:0]}) * 36'({1'b1, b[22:12]});
            e1   <= 11'(a[30:23]) + 11'(b[30:23]) - 11'sd127;
            s1   <= a[31] ^ b[31];
            nan1 <= (a[30:23] == 8'hFF) || (b[30:23] == 8'hFF);
            z1   <= (a[30:23] == 8'h00) || (b[30:23] == 8'h00);
            v1   <= vin;
            // S2
            p2   <= {ph1, 12'b0} + {12'b0, pl1};
            e2 <= e1; s2 <= s1; nan2 <= nan1; z2 <= z1; v2 <= v1;
            // S3
            y    <= r;
            vout <= v2;
        end
endmodule
