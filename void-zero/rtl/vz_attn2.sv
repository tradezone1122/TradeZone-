// VOID ZERO RTL — A2: attention engine on the SIMD vector unit (rtl/vz_vpu_simd.sv), MAC-array formulation.
// Replaces the per-row DOT / AXPY command stream of rtl/vz_attn.sv (2n + 7 commands per head) by 8 commands per head:
//   MV   scores_j = (q . K_j) * scale          (fused MAC, one L-wide chunk of K per cycle, pipelined tree)
//   MAX, SUBS, EXP, SUM, RECIP, SCALE           (softmax on L lanes, max-subtracted)
//   VM   out = sum_j p_j V_j                    (fused MAC, one L-wide chunk of V per cycle, accumulators on chip)
// Parameters come from a 12-word DESCRIPTOR in the data memory (32-bit word addresses, so the KV cache is not limited
// to 64 K words):  0 q  1 K  2 V  3 n  4 D  5 out  6 scale (address of the fp32 scale)  7 scr (n + 2 words)
//                  8 G (query heads sharing this K / V: GQA; 0 = 1)  9 kvstride (words between cached positions,
//                  e.g. n_kv_heads * D for an interleaved cache)  10 qstride  11 ostride (between query / output heads)
// KV cache: K_j = K + j * kvstride, V_j = V + j * kvstride for j < n (n = current length -> causal for decode).
// Model: tools/vz_simd.py attn2_cmds / attn2_exec (bit-exact). Errors: n = 0, D = 0 or G > 256 -> 10; a VPU error
// aborts and is reported (VPU code; 12 = D > DMAX).
module vz_attn2 (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         start,
    input  logic [31:0]  desc,
    output logic         busy,
    output logic         done,
    output logic [3:0]   err,
    // descriptor read (VPU host read port; the VPU is idle while descriptors are read)
    output logic [31:0]  mem_ra,
    input  logic [31:0]  mem_rd,
    // SIMD VPU command master
    output logic         m_valid,
    input  logic         m_ready,
    output logic [4:0]   m_op,
    output logic [15:0]  m_len, m_rows, m_stride,
    output logic [31:0]  m_a, m_b, m_d, m_s,
    input  logic         m_done,
    input  logic         m_err,
    input  logic [3:0]   m_code
`ifdef FORMAL
    , output logic [2:0] f_st, output logic [8:0] f_h, output logic [3:0] f_c     // rtl/formal/fv_attn2.sv only
    , output logic [8:0] f_G, output logic [3:0] f_ri, output logic f_rv, output logic [383:0] f_P
`endif
);
    localparam logic [2:0] I = 3'd0, RD = 3'd1, CHK = 3'd2, ISS = 3'd3, WT = 3'd4;
    logic [2:0]  st;
    logic [31:0] P [0:11];
    logic [3:0]  ri;
    logic        rv;
    logic [3:0]  c;                   // command within the head (0..7)
    logic [8:0]  h, G;
    logic [31:0] q, o, scr, n;
    assign busy = (st != I);
`ifdef FORMAL
    assign f_st = st; assign f_h = h; assign f_c = c; assign f_G = G; assign f_ri = ri; assign f_rv = rv;
    for (genvar k = 0; k < 12; k++) begin : g_fp
        assign f_P[32*k +: 32] = P[k];
    end
`endif
    assign mem_ra = desc + 32'(ri);
    always_comb begin
        q   = P[0] + 32'(h) * P[10];
        o   = P[5] + 32'(h) * P[11];
        scr = P[7];
        n   = P[3];
        m_op = 5'd0; m_len = '0; m_a = '0; m_b = '0; m_d = '0; m_s = '0; m_rows = '0; m_stride = '0;
        case (c)
            4'd0: begin m_op = 5'd16; m_len = P[4][15:0]; m_a = q; m_b = P[1]; m_d = scr; m_s = P[6];
                        m_rows = n[15:0]; m_stride = P[9][15:0]; end
            4'd1: begin m_op = 5'd12; m_len = n[15:0]; m_a = scr; m_d = scr + n; end
            4'd2: begin m_op = 5'd15; m_len = n[15:0]; m_a = scr; m_d = scr; m_s = scr + n; end
            4'd3: begin m_op = 5'd4;  m_len = n[15:0]; m_a = scr; m_d = scr; end
            4'd4: begin m_op = 5'd11; m_len = n[15:0]; m_a = scr; m_d = scr + n; end
            4'd5: begin m_op = 5'd9;  m_len = 16'd1;   m_a = scr + n; m_d = scr + n + 32'd1; end
            4'd6: begin m_op = 5'd2;  m_len = n[15:0]; m_a = scr; m_d = scr; m_s = scr + n + 32'd1; end
            default: begin m_op = 5'd17; m_len = P[4][15:0]; m_a = scr; m_b = P[2]; m_d = o;
                        m_rows = n[15:0]; m_stride = P[9][15:0]; end
        endcase
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= I; done <= 1'b0; err <= '0; m_valid <= 1'b0; ri <= '0; rv <= 1'b0; c <= '0; h <= '0; G <= '0;
            for (int k = 0; k < 12; k++) P[k] <= '0;
        end else begin
            done <= 1'b0;
            case (st)
                I: if (start) begin ri <= '0; rv <= 1'b0; err <= '0; st <= RD; end
                RD: begin                                       // read port latency 1: word ri arrives next cycle
                    rv <= (ri < 4'd12);
                    if (rv) P[ri - 4'd1] <= mem_rd;
                    if (ri < 4'd12) ri <= ri + 4'd1;
                    else if (!rv) st <= CHK;
                end
                CHK: begin
                    if (P[3] == 32'd0 || P[4] == 32'd0 || P[3] > 32'hFFFF || P[4] > 32'hFFFF || P[8] > 32'd256) begin
                        err <= 4'd10; done <= 1'b1; st <= I;
                    end else begin
                        G <= (P[8] == 32'd0) ? 9'd1 : P[8][8:0]; h <= '0; c <= '0; m_valid <= 1'b1; st <= ISS;
                    end
                end
                ISS: if (m_ready) begin m_valid <= 1'b0; st <= WT; end
                WT: if (m_done) begin
                    if (m_err) begin err <= m_code; done <= 1'b1; st <= I; end
                    else if (c == 4'd7) begin
                        c <= '0;
                        if (h + 9'd1 == G) begin done <= 1'b1; st <= I; end
                        else begin h <= h + 9'd1; m_valid <= 1'b1; st <= ISS; end
                    end else begin c <= c + 4'd1; m_valid <= 1'b1; st <= ISS; end
                end
                default: st <= I;
            endcase
        end
    end
endmodule
