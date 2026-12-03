// H9 formal: the multiplier-free bit-plane lanes equal a plain sum of products.
// Wrapper: lane output vs a 2-stage-delayed reference dot (same enable / valid behaviour), checked every cycle
// (sat -tempinduct: base case + induction). The monolithic 64-element proof times out in Yosys' SAT solver, so the
// proof is COMPOSITIONAL (and so is the claim): parameter EL = 0..63 assumes every activation except element EL is
// zero; all 64 codes and that activation are free -> the lane computes code[EL] * act[EL] exactly, for every element
// position (both nibbles of the Q4 packing, all 8 bit planes of Q8). That the lane then ADDS the 64 terms correctly
// is argued from its structure (exact integer adders, no intermediate overflow: 8 x -128 fits the 11-bit partials,
// 64 x -128 the 14-bit planes) and checked by simulation — it is NOT machine-proved (docs/H2_H9_RTL.md).
module fv_q8_lane #(parameter int EL = 0) (input logic clk, input logic en, input logic in_valid, input logic [511:0] codes, input logic [511:0] act);
    logic rst_n = 1'b1;
    logic ov; logic signed [31:0] dot;
    vz_q8_lane dut(.clk(clk), .rst_n(rst_n), .en(en), .in_valid(in_valid), .codes(codes), .act(act), .out_valid(ov), .dot(dot));
    logic signed [31:0] ref0, ref1; logic v0, v1;
    logic signed [31:0] s;
    always_comb begin
        s = 0;
        for (int k = 0; k < 64; k++) s = s + $signed({1'b0, codes[8*k +: 8]}) * $signed(act[8*k +: 8]);
    end
    initial begin ref0 = 0; ref1 = 0; v0 = 0; v1 = 0; end
    always_ff @(posedge clk) if (en) begin ref0 <= s; v0 <= in_valid; ref1 <= ref0; v1 <= v0; end
    always_comb
        for (int k = 0; k < 64; k++) if (k != EL) assume (act[8*k +: 8] == 8'd0);
    always_comb begin
        assert (ov == v1);
        assert (dot == ref1);
    end
endmodule

module fv_q4_lane #(parameter int EL = 0) (input logic clk, input logic en, input logic in_valid, input logic [255:0] codes, input logic [511:0] act);
    logic rst_n = 1'b1;
    logic ov; logic signed [31:0] dot;
    vz_qmv_lane dut(.clk(clk), .rst_n(rst_n), .en(en), .in_valid(in_valid), .codes(codes), .act(act), .out_valid(ov), .dot(dot));
    logic signed [31:0] ref0, ref1; logic v0, v1;
    logic signed [31:0] s;
    always_comb begin
        s = 0;
        for (int k = 0; k < 64; k++)
            s = s + $signed({1'b0, (k < 32) ? codes[8*k +: 4] : codes[8*(k-32) + 4 +: 4]}) * $signed(act[8*k +: 8]);
    end
    initial begin ref0 = 0; ref1 = 0; v0 = 0; v1 = 0; end
    always_ff @(posedge clk) if (en) begin ref0 <= s; v0 <= in_valid; ref1 <= ref0; v1 <= v0; end
    always_comb
        for (int k = 0; k < 64; k++) if (k != EL) assume (act[8*k +: 8] == 8'd0);
    always_comb begin
        assert (ov == v1);
        assert (dot == ref1);
    end
endmodule
