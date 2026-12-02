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
    always_ff @(posedge clk)
        if (en) begin
            d1 <= i2f(dot); s1 <= f16_to_f32(wmeta[15:0]); m1 <= f16_to_f32(wmeta[31:16]);
            sx1 <= ameta[31:0]; xs1 <= ameta[63:32];
            d2 <= d1; ss2 <= fp_mul(s1, sx1); q2 <= fp_mul(m1, xs1);
            t <= fp_mul(d2, ss2); q <= q2;
        end
endmodule
