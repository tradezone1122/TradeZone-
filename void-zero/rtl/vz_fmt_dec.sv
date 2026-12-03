// VOID ZERO RTL — A-item: low-precision weight format decoders -> IEEE fp32 (combinational, exact: every value of these
// formats is representable in fp32 except MXFP4 overflow to +-inf at scale 254 x 6, which matches ldexpf in C).
//   fmt 0  BF16        code[15:0]                      fp32 = {code, 16'b0} (NaN payload kept)
//   fmt 1  FP8 E4M3    code[7:0]  (OCP FP8: bias 7, no inf, S.1111.111 = NaN, max 448)
//   fmt 2  FP8 E5M2    code[7:0]  (OCP FP8: bias 15, IEEE-style inf / NaN)
//   fmt 3  MXFP4 E2M1  code[3:0] with the block's E8M0 scale `scale` (2^(scale-127); scale 255 = NaN, OCP MX v1.0)
//          — the same decode as src/vz_qgemm.c (vz_e2m1 table x ldexpf).
// NaN output: 32'h7FC00000 with the input sign (fp8 / mx); BF16 keeps its bits. Test: tests/test_rtl_fmt.py (exhaustive).
module vz_fmt_dec (
    input  logic [1:0]  fmt,
    input  logic [15:0] code,
    input  logic [7:0]  scale,
    output logic [31:0] y
);
    logic        s, nan, inf;
    logic [3:0]  M;                 // integer significand (hidden bit included), value = M * 2^E
    logic signed [10:0] E, ef;      // ef = fp32 unbiased exponent of the leading one
    logic [2:0]  p;                 // position of the leading one of M
    logic [22:0] frac;
    logic [7:0]  ce;
    always_comb begin
        s = 1'b0; nan = 1'b0; inf = 1'b0; M = '0; E = '0;
        unique case (fmt)
            2'd1: begin
                s = code[7];
                if (code[6:0] == 7'h7F) nan = 1'b1;
                else if (code[6:3] != 0) begin M = {1'b1, code[2:0]}; E = 11'($signed({7'b0, code[6:3]})) - 11'sd10; end
                else begin M = {1'b0, code[2:0]}; E = -11'sd9; end
            end
            2'd2: begin
                s = code[7];
                if (code[6:2] == 5'h1F) begin nan = (code[1:0] != 0); inf = (code[1:0] == 0); end
                else if (code[6:2] != 0) begin M = {2'b01, code[1:0]}; E = 11'($signed({6'b0, code[6:2]})) - 11'sd17; end
                else begin M = {2'b00, code[1:0]}; E = -11'sd16; end
            end
            2'd3: begin
                s = code[3];
                if (scale == 8'hFF) nan = 1'b1;
                else if (code[2:1] != 0) begin M = {3'b001, code[0]}; E = 11'($signed({9'b0, code[2:1]})) - 11'sd2; end
                else begin M = {3'b000, code[0]}; E = -11'sd1; end
                E = E + 11'($signed({3'b0, scale})) - 11'sd127;
            end
            default: ;
        endcase
        p = M[3] ? 3'd3 : M[2] ? 3'd2 : M[1] ? 3'd1 : 3'd0;
        ef = E + 11'($signed({8'b0, p}));
        frac = '0; ce = '0;
        if (ef >= -11'sd126) begin                      // normal
            ce = 8'(ef + 11'sd127);
            frac = 23'({M, 20'b0} << (3'd3 - p));        // leading one moved to bit 23 and dropped
        end else if (M != 0) begin                       // subnormal: field = M * 2^(E+149), exact (E >= -149)
            frac = 23'(32'(M) << (E + 11'sd149));
        end
        if (fmt == 2'd0) y = {code, 16'b0};
        else if (nan) y = {s, 31'h7FC00000};
        else if (inf || (M != 0 && ef > 11'sd127)) y = {s, 8'hFF, 23'b0};
        else if (M == 0) y = {s, 31'b0};
        else y = {s, ce, frac};
    end
endmodule
