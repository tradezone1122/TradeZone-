// VOID ZERO RTL — H4 attention engine: one attention head (single query) over n cached positions, driving the VPU.
//   scores_j = q . K_j            (DOT, j = 0..n-1)
//   s        = scores * scale     (SCALE; scale = fp32 at address `scale`, e.g. 1/sqrt(D))
//   p        = softmax(s)         (MAX, SUBS, EXP, SUM, RECIP, SCALE: numerically safe max subtraction)
//   out      = sum_j p_j V_j      (SCALE of V_0, then AXPY for j = 1..n-1)
// q: D words; K / V: n rows of D words (row-major, the KV cache of one head); out: D words; scratch: n + 2 words at
// out + D. Command sequence = tools/vz_vpu.py attn_cmds (2n + 7 VPU commands), so results are bit-identical to that
// model. Causality / the KV length is the host's (or the sequencer's) n; GQA = the same K / V for several q heads.
// Errors: n = 0 or D = 0 -> err 10; a VPU error aborts the head and is reported (err = VPU code).
module vz_attn (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         start,
    input  logic [15:0]  q, k, v, n, dd, out, scale,
    output logic         busy,
    output logic         done,
    output logic [3:0]   err,
    // VPU command master
    output logic         m_valid,
    input  logic         m_ready,
    output logic [4:0]   m_op,
    output logic [15:0]  m_len, m_a, m_b, m_d, m_s,
    input  logic         m_done,
    input  logic         m_err,
    input  logic [3:0]   m_code
);
    localparam logic [1:0] I = 2'd0, ISS = 2'd1, WT = 2'd2;
    logic [1:0]  st;
    logic [15:0] Q, V, N, D, O, S, scr, c, kp, vp;
    logic [16:0] ncmd;
    assign busy = (st != I);
    always_comb begin
        ncmd = 17'(N) * 17'd2 + 17'd7;
        m_op = 5'd0; m_len = '0; m_a = '0; m_b = '0; m_d = '0; m_s = '0;
        if (c < N) begin
            m_op = 5'd13; m_len = D; m_a = Q; m_b = kp; m_d = 16'(scr + c);
        end else if (17'(c) < 17'(N) + 17'd8) begin
            case (16'(c - N))
                16'd0: begin m_op = 5'd2;  m_len = N; m_a = scr; m_d = scr; m_s = S; end
                16'd1: begin m_op = 5'd12; m_len = N; m_a = scr; m_d = 16'(scr + N); end
                16'd2: begin m_op = 5'd15; m_len = N; m_a = scr; m_d = scr; m_s = 16'(scr + N); end
                16'd3: begin m_op = 5'd4;  m_len = N; m_a = scr; m_d = scr; end
                16'd4: begin m_op = 5'd11; m_len = N; m_a = scr; m_d = 16'(scr + N); end
                16'd5: begin m_op = 5'd9;  m_len = 16'd1; m_a = 16'(scr + N); m_d = 16'(scr + N + 16'd1); end
                16'd6: begin m_op = 5'd2;  m_len = N; m_a = scr; m_d = scr; m_s = 16'(scr + N + 16'd1); end
                default: begin m_op = 5'd2; m_len = D; m_a = V; m_d = O; m_s = scr; end
            endcase
        end else begin                                     // j = c - N - 7 >= 1
            m_op = 5'd10; m_len = D; m_a = vp; m_b = O; m_d = O; m_s = 16'(scr + (c - N - 16'd7));
        end
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= I; done <= 1'b0; err <= '0; m_valid <= 1'b0;
            Q <= '0; V <= '0; N <= '0; D <= '0; O <= '0; S <= '0; scr <= '0; c <= '0; kp <= '0; vp <= '0;
        end else begin
            done <= 1'b0;
            case (st)
                I: if (start) begin
                    if (n == 16'd0 || dd == 16'd0) begin err <= 4'd10; done <= 1'b1; end
                    else begin
                        Q <= q; V <= v; N <= n; D <= dd; O <= out; S <= scale; scr <= 16'(out + dd);
                        c <= '0; kp <= k; vp <= 16'(v + dd); err <= '0; m_valid <= 1'b1; st <= ISS;
                    end
                end
                ISS: if (m_ready) begin m_valid <= 1'b0; st <= WT; end
                WT: if (m_done) begin
                    if (m_err) begin err <= m_code; done <= 1'b1; st <= I; end
                    else begin
                        if (c < N) kp <= 16'(kp + D);
                        if (17'(c) >= 17'(N) + 17'd8) vp <= 16'(vp + D);
                        c <= c + 16'd1;
                        if (17'(c) + 17'd1 == ncmd) begin done <= 1'b1; st <= I; end
                        else begin m_valid <= 1'b1; st <= ISS; end
                    end
                end
                default: st <= I;
            endcase
        end
    end
endmodule
