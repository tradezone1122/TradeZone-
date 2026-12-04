// VOID ZERO RTL — epilogue datapath of one tile lane (EPI = 1 of rtl/vz_tile.sv).
// Stage E1 (registered on in_valid): t = f32(dot) * (s * sx),  q = m * xs        (s, m: f16 of wmeta; sx, xs: f32 of ameta)
// Stage E2 (accumulators, updated when acc_valid): acc = first ? t : acc + t,  off = first ? q : off + q
// y = (acc + t) + (off + q) of the current group, i.e. the row result when the current group is the last one.
// Arithmetic: rtl/vz_fp32.svh (IEEE binary32, round to nearest even, flush-to-zero). Reference: tools/vz_hdl.py epilogue_ref.
// mx = 1 (MXFP4, rtl/vz_mx_lane.sv dots; wmeta[7:0] = E8M0 scale of block 0 (k 0..31), wmeta[15:8] of block 1):
//   E1: d = f32(dot) * P(e0) + f32(dot_hi) * P(e1),  t = d * sx,  q = 0      P(e) = 2^(e - 128) (the lanes compute
//   2 * e2m1), built from the exponent bits: e <= 1 gives 0 (2^-127 / 2^-128 are subnormal: flush-to-zero).
//   Reference: tools/vz_a5.py mx_epilogue_ref. mx = 0: exactly the behaviour above (dot_hi ignored).
module vz_epi_lane (
    input  logic               clk,
    input  logic               en,         // 0 = stall
    input  logic               in_valid,
    input  logic signed [31:0] dot,
    input  logic               mx,         // 1: MXFP4 group (see header)
    input  logic signed [31:0] dot_hi,     // MXFP4: dot of block 1 (dot = block 0)
    input  logic [31:0]        wmeta,      // {min f16, scale f16}
    input  logic [63:0]        ameta,      // {xs f32, sx f32}
    input  logic               acc_valid,  // E1 holds a valid group (one cycle after in_valid)
    input  logic               first,      // that group is group 0 of its row
    output logic [31:0]        y
);
    `include "vz_fp32.svh"
    logic [31:0] t_r, q_r, acc, off, acc_n, off_n;
    logic [31:0] c_d, c_s, c_m, c_ss, c_t, c_q;
    // one function call per continuous assignment: Verilator 5.020 mis-simulated nested / repeated calls of the same
    // automatic function inside one clocked block (Icarus did not); this form is equivalent on both simulators.
    assign c_d  = i2f(dot);
    assign c_s  = f16_to_f32(wmeta[15:0]);
    assign c_m  = f16_to_f32(wmeta[31:16]);
    assign c_ss = fp_mul(c_s, ameta[31:0]);
    // MXFP4 path
    logic [31:0] c_dh, c_p0, c_p1, c_m0, c_m1, c_dmx, c_ta, c_tb, c_qm;
    assign c_dh  = i2f(dot_hi);
    assign c_p0  = (wmeta[7:0]  <= 8'd1) ? 32'h0 : {1'b0, wmeta[7:0]  - 8'd1, 23'h0};
    assign c_p1  = (wmeta[15:8] <= 8'd1) ? 32'h0 : {1'b0, wmeta[15:8] - 8'd1, 23'h0};
    assign c_m0  = fp_mul(c_d, c_p0);
    assign c_m1  = fp_mul(c_dh, c_p1);
    assign c_dmx = fp_add(c_m0, c_m1);
    assign c_ta  = mx ? c_dmx : c_d;
    assign c_tb  = mx ? ameta[31:0] : c_ss;
    assign c_t  = fp_mul(c_ta, c_tb);
    assign c_qm = fp_mul(c_m, ameta[63:32]);
    assign c_q  = mx ? 32'h0 : c_qm;
    always_ff @(posedge clk)
        if (en && in_valid) begin
            t_r <= c_t;
            q_r <= c_q;
        end
    assign acc_n = first ? t_r : fp_add(acc, t_r);
    assign off_n = first ? q_r : fp_add(off, q_r);
    always_ff @(posedge clk)
        if (en && acc_valid) begin acc <= acc_n; off <= off_n; end
    assign y = fp_add(acc_n, off_n);
endmodule
