// VOID ZERO RTL (H1.1) — products of rtl/vz_epi_pipe.sv (P1..P3): t = f32(dot) * (s * sx), q = m * xs; one fp32 multiply per stage, latency 3.
module vz_epi_prod (
    input  logic               clk,
    input  logic               en,
    input  logic signed [31:0] dot,
    input  logic [31:0]        wmeta,
    input  logic [63:0]        ameta,
    output logic [31:0]        t,
    output logic [31:0]        q
);
    `include "vz_fp32.svh"
    logic [31:0] d1, s1, m1, sx1, xs1, d2, ss2, q2;
    logic [31:0] c_d, c_s, c_m, c_ss, c_q, c_t;
    // one function call per continuous assignment: Verilator 5.020 mis-simulated nested / repeated calls of the same
    // automatic function inside one clocked block (Icarus did not); this form is equivalent on both simulators.
    assign c_d  = i2f(dot);
    assign c_s  = f16_to_f32(wmeta[15:0]);
    assign c_m  = f16_to_f32(wmeta[31:16]);
    assign c_ss = fp_mul(s1, sx1);
    assign c_q  = fp_mul(m1, xs1);
    assign c_t  = fp_mul(d2, ss2);
    always_ff @(posedge clk)
        if (en) begin
            d1 <= c_d; s1 <= c_s; m1 <= c_m;
            sx1 <= ameta[31:0]; xs1 <= ameta[63:32];
            d2 <= d1; ss2 <= c_ss; q2 <= c_q;
            t <= c_t; q <= q2;
        end
endmodule
