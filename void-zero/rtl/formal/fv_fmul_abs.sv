// F8 lemmas B-D for rtl/vz_fmul_pipe.sv (run by run_fmul_split.sh). The proof copy vz_fmul_pipe_abs.sv is the RTL with
// exactly the two S1 product expressions replaced by free inputs (sed in run_fmul_split.sh); nothing else changes.
//   fv_fmul_abs : for ANY partial products PL, PH supplied with (a, b), the output 3 enabled cycles later is
//                 fp_mul_p(a, b, {PH, 12'b0} + PL)  (pipeline transport, normalise, round, specials)   [lemma B/C]
//   fv_fmul_p   : fp_mul_p(a, b, {1,a[22:0]} * {1,b[22:0]}) == fp_mul(a, b)                         [lemma D]
// With lemma A (fv_fmul_product.py: the RTL's PL / PH add up to that product, no truncation): y == fp_mul(a, b).
function automatic logic [31:0] fp_mul_p(input logic [31:0] a, input logic [31:0] b, input logic [47:0] p);
    logic        s, gd, st;
    logic [23:0] m;
    logic [24:0] mr;
    integer      e;
    logic [31:0] r;
    s = a[31] ^ b[31];
    if (a[30:23] == 8'hFF || b[30:23] == 8'hFF) r = 32'h7FC00000;
    else if (a[30:23] == 0 || b[30:23] == 0) r = {s, 31'b0};
    else begin
        e = 32'(a[30:23]) + 32'(b[30:23]) - 127;
        if (p[47]) begin m = p[47:24]; gd = p[23]; st = |p[22:0]; e = e + 1; end
        else       begin m = p[46:23]; gd = p[22]; st = |p[21:0]; end
        mr = {1'b0, m} + {24'b0, gd & (st | m[0])};
        if (mr[24]) begin mr = mr >> 1; e = e + 1; end
        if (e >= 255)    r = {s, 8'hFF, 23'b0};
        else if (e <= 0) r = {s, 31'b0};
        else             r = {s, 8'(e), mr[22:0]};
    end
    fp_mul_p = r;
endfunction

module fv_fmul_abs (input logic clk, input logic [31:0] a, input logic [31:0] b, input logic [35:0] PL,
                    input logic [35:0] PH);
    logic [2:0] step = 3'd0;
    logic [31:0] a0, b0, y;
    logic [35:0] pl0, ph0;
    logic vout;
    always_ff @(posedge clk) if (step != 3'd7) step <= step + 3'd1;
    always_ff @(posedge clk) if (step == 3'd1) begin a0 <= a; b0 <= b; pl0 <= PL; ph0 <= PH; end
    vz_fmul_pipe dut (.clk(clk), .rst_n(step != 3'd0), .en(1'b1), .vin(step == 3'd1), .a(a), .b(b), .pl_in(PL),
                      .ph_in(PH), .vout(vout), .y(y));
    always_comb if (step == 3'd4) assert (vout && y == fp_mul_p(a0, b0, {ph0, 12'b0} + {12'b0, pl0}));
endmodule

module fv_fmul_p (input logic [31:0] a, input logic [31:0] b);
    `include "vz_fp32.svh"
    always_comb assert (fp_mul_p(a, b, 48'({1'b1, a[22:0]}) * 48'({1'b1, b[22:0]})) == fp_mul(a, b));
endmodule
