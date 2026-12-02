// VOID ZERO RTL (H1.1) — pipelined fp32 epilogue of one tile lane (EPI = 2 of rtl/vz_tile.sv).
// Same arithmetic and the same per-row order as vz_epi_lane / tools/vz_hdl.py epilogue_ref (bit-identical results):
//   t_g = f32(dot_g) * (s_g * sx_g),  q_g = m_g * xs_g;  acc = t_0 + t_1 + ...,  off = q_0 + q_1 + ...;  y = acc + off
// but no combinational path contains more than one fp32 multiply or one fp32 adder stage:
//   P1  i2f(dot), f16->f32(s), f16->f32(m)           P2  s*sx, m*xs           P3  t = dot*(s*sx)
//   L1..L3  accumulation loop: 3-stage adder (vz_fadd_pipe) whose output feeds its own input
//   Y1..Y3  y = acc + off (3-stage adder), only for the last group of a row
// Row interleaving: the accumulator loop has a latency of IL = 3 cycles, so consecutive groups of the SAME row must
// arrive exactly IL slots apart; the IL slots in between carry other rows (the tile issues IL row blocks
// round-robin per group). A slot with in_valid = 0 (bubble: ragged last row block) keeps the loop value unchanged.
// en = 0 stalls the whole unit (all registers hold; slot timing is counted in enabled cycles only).
// Latency in -> out: 9 enabled cycles. tok_in/tok_out: a slot marker for every slot, valid or bubble (completion count).
module vz_epi_pipe #(
    parameter int TW = 10                 // tag width (result index travelling with the row)
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               en,
    input  logic               tok_in,
    input  logic               in_valid,
    input  logic               first,     // group 0 of its row
    input  logic               last,      // last group of its row
    input  logic [TW-1:0]      tag,
    input  logic signed [31:0] dot,
    input  logic [31:0]        wmeta,     // {min f16, scale f16}
    input  logic [63:0]        ameta,     // {xs f32, sx f32}
    output logic               tok_out,
    output logic               out_valid, // y valid (last group of a valid row)
    output logic [TW-1:0]      out_tag,
    output logic [31:0]        y
);
    localparam int IL = 3;

    // ------------------------------------------------ control shift register: P1 P2 P3 | L1 L2 L3 | Y1 Y2 Y3
    logic [8:0] c_tok, c_v, c_first, c_last;
    logic [TW-1:0] c_tag [9];
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            c_tok <= '0; c_v <= '0; c_first <= '0; c_last <= '0;
        end else if (en) begin
            c_tok   <= {c_tok[7:0], tok_in};
            c_v     <= {c_v[7:6], c_v[5] & c_last[5], c_v[4:0], in_valid & tok_in};
            c_first <= {c_first[7:0], first};
            c_last  <= {c_last[7:0], last};
        end
    always_ff @(posedge clk)
        if (en) begin
            c_tag[0] <= tag;
            for (int ti = 1; ti < 9; ti++) c_tag[ti] <= c_tag[ti-1];
        end

    // ------------------------------------------------ P1..P3: products
    logic [31:0] t3, q3;
    vz_epi_prod u_prod (.clk(clk), .en(en), .dot(dot), .wmeta(wmeta), .ameta(ameta), .t(t3), .q(q3));

    // ------------------------------------------------ L1..L3: accumulation loops (row-interleaved, IL = 3)
    logic        lv, lf;
    logic [31:0] acc, off;
    assign lv = c_v[2];                    // slot in P3 is valid
    assign lf = c_first[2];
    vz_fadd_pipe u_acc (.clk(clk), .en(en), .opa(acc), .opb(t3), .use_sum(lv & ~lf), .byp(lv ? t3 : acc), .sum(acc));
    vz_fadd_pipe u_off (.clk(clk), .en(en), .opa(off), .opb(q3), .use_sum(lv & ~lf), .byp(lv ? q3 : off), .sum(off));

    // ------------------------------------------------ Y1..Y3: y = acc + off for the last group of a row
    vz_fadd_pipe u_y (.clk(clk), .en(en), .opa(acc), .opb(off), .use_sum(1'b1), .byp(32'b0), .sum(y));
    assign tok_out   = c_tok[8];
    assign out_valid = c_v[8];
    assign out_tag   = c_tag[8];

    /* verilator lint_off UNUSEDSIGNAL */
    logic unused;
    assign unused = ^c_first[8:3] ^ (^c_last[8:6]) ^ (^c_last[4:0]);
    /* verilator lint_on UNUSEDSIGNAL */
    // IL is documentation of the loop latency (3 registers in vz_fadd_pipe)
    initial if (IL != 3) $error("vz_epi_pipe: IL must equal the vz_fadd_pipe latency");
endmodule

