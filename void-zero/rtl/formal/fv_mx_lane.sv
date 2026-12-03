// A7 formal: rtl/vz_mx_lane.sv equals a plain sum of products of 2*e2m1(code) and act, per MX block (k < 32, k >= 32).
// Same compositional method as fv_lanes.sv (H9): parameter EL = 0..63 assumes every activation but element EL is zero;
// all 64 codes and that activation are free. Proves the decode and the per-element product (incl. the -16 sign plane)
// at every position; the 32-term addition is argued from exact adder widths and checked in simulation
// (tests/test_rtl_mx_lane.py) — it is not machine-proved.
module fv_mx_lane #(parameter int EL = 0) (input logic clk, input logic en, input logic in_valid,
                                           input logic [255:0] codes, input logic [511:0] act);
    logic rst_n = 1'b1;
    logic ov; logic signed [31:0] lo, hi;
    vz_mx_lane dut(.clk(clk), .rst_n(rst_n), .en(en), .in_valid(in_valid), .codes(codes), .act(act), .out_valid(ov),
                   .dot_lo(lo), .dot_hi(hi));
    function automatic logic signed [31:0] v2(input logic [3:0] c);
        logic signed [31:0] m;
        case (c[2:0]) 3'd0: m = 0; 3'd1: m = 1; 3'd2: m = 2; 3'd3: m = 3;
                      3'd4: m = 4; 3'd5: m = 6; 3'd6: m = 8; default: m = 12; endcase
        v2 = c[3] ? -m : m;
    endfunction
    logic signed [31:0] slo, shi, r0lo, r0hi, r1lo, r1hi; logic v0, v1;
    always_comb begin
        slo = 0; shi = 0;
        for (int k = 0; k < 32; k++) slo = slo + v2(codes[8*k +: 4]) * $signed(act[8*k +: 8]);
        for (int k = 32; k < 64; k++) shi = shi + v2(codes[8*(k-32) + 4 +: 4]) * $signed(act[8*k +: 8]);
    end
    initial begin r0lo = 0; r0hi = 0; r1lo = 0; r1hi = 0; v0 = 0; v1 = 0; end
    always_ff @(posedge clk) if (en) begin r0lo <= slo; r0hi <= shi; v0 <= in_valid; r1lo <= r0lo; r1hi <= r0hi; v1 <= v0; end
    always_comb
        for (int k = 0; k < 64; k++) if (k != EL) assume (act[8*k +: 8] == 8'd0);
    always_comb begin
        assert (ov == v1);
        assert (lo == r1lo);
        assert (hi == r1hi);
    end
endmodule
