// F8 formal: the pipelined fp32 units are bit-identical to the combinational reference functions (rtl/vz_fp32.svh
// fp_add / fp_mul, themselves bit-exact vs tools/vz_hdl.py in simulation) for EVERY pair of 32-bit inputs.
//   fv_fadd_split : fpa_s3(fpa_s2(fpa_s1(a, b))) == fp_add(a, b)          (combinational, SAT over 2^64 inputs)
//   fv_fmul_pipe  : vz_fmul_pipe output 3 enabled cycles after (a, b) == fp_mul(a, b)   (BMC from reset, 4 steps;
//                   the pipeline has no state older than 3 cycles, so this covers every input)
module fv_fadd_split (input logic [31:0] a, input logic [31:0] b);
    `include "vz_fp32.svh"
    always_comb assert (fpa_s3(fpa_s2(fpa_s1(a, b))) == fp_add(a, b));
endmodule

module fv_fmul_pipe (input logic clk, input logic [31:0] a, input logic [31:0] b);
    `include "vz_fp32.svh"
    logic [2:0] step = 3'd0;
    logic [31:0] a0, b0, y;
    logic vout;
    always_ff @(posedge clk) if (step != 3'd7) step <= step + 3'd1;
    always_ff @(posedge clk) if (step == 3'd1) begin a0 <= a; b0 <= b; end
    vz_fmul_pipe dut (.clk(clk), .rst_n(step != 3'd0), .en(1'b1), .vin(step == 3'd1), .a(a), .b(b), .vout(vout), .y(y));
    always_comb if (step == 3'd4) assert (vout && y == fp_mul(a0, b0));
endmodule
