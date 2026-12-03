// VOID ZERO RTL — epilogue datapath of one tile lane (EPI = 1 of rtl/vz_tile.sv).
// Stage E1 (registered on in_valid): t = f32(dot) * (s * sx),  q = m * xs        (s, m: f16 of wmeta; sx, xs: f32 of ameta)
// Stage E2 (accumulators, updated when acc_valid): acc = first ? t : acc + t,  off = first ? q : off + q
// y = (acc + t) + (off + q) of the current group, i.e. the row result when the current group is the last one.
// Arithmetic: rtl/vz_fp32.svh (IEEE binary32, round to nearest even, flush-to-zero). Reference: tools/vz_hdl.py epilogue_ref.
module vz_epi_lane (
    input  logic               clk,
    input  logic               en,         // 0 = stall
    input  logic               in_valid,
    input  logic signed [31:0] dot,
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
    assign c_t  = fp_mul(c_d, c_ss);
    assign c_q  = fp_mul(c_m, ameta[63:32]);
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
