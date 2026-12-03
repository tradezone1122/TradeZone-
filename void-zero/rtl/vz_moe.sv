// VOID ZERO RTL — H5 MoE engine: router post-processing (gating + top-k selection) and the weighted combine of the
// selected experts' outputs, driving the VPU (bit-exact model: tools/vz_vpu.py moe_route / moe_combine).
//
// ROUTE (start_route): E <= MAXE (default 1024) router logits at `logits`, 1 <= k <= 31, k <= E
//   mode 0: p = softmax(logits) (MAX/SUBS/EXP/SUM/RECIP/SCALE), key = value = p           (OLMoE, Qwen-MoE)
//   mode 1: s = sigmoid(logits); key = s + bias (selection only), value = s                (DeepSeek-V3 / Kimi style)
//   top-k: k scans over the E keys with a strict '>' in ascending order (ties -> lowest expert index), using an
//   E-bit "already selected" mask; cost 2 cycles per key per selected expert (2*E*k: a bottleneck for large E,
//   see docs/ARCHITECTURE_REVIEW.md); total order on fp32 bit patterns (as the VPU MAX).
//   weights[j] = value[id_j]  -> wout ; ids (uint32) -> idout ; renorm (unless no_renorm): w /= sum(w);
//   finally w *= mem[scale] (routed scaling factor; 1.0 for none).   scratch: 2E + 2 words at scr.
// COMB (start_comb): out = sum_j w[j] * Y_j, Y_j at y + j*D (expert outputs, from QMV tiles): SCALE, then AXPY.
// The expert FFNs themselves are QMV work (rtl/vz_tile.sv / vz_qmv_lane.sv / vz_q8_lane.sv), not this engine.
// Errors: E = 0, E > MAXE, k = 0, k > E (ROUTE) or k = 0 / D = 0 (COMB) -> err 10; VPU errors are passed on.
module vz_moe #(
    parameter int MAXE = 1024
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         start_route,
    input  logic         start_comb,
    input  logic [15:0]  logits, bias, scale, wout, idout, scr, y, wts, out,
    input  logic [10:0]  ne,
    input  logic [4:0]   kk,
    input  logic         mode,
    input  logic         no_renorm,
    input  logic [15:0]  dd,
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
    input  logic [3:0]   m_code,
    // VPU memory port (used while the VPU is idle)
    output logic         mem_we,
    output logic [15:0]  mem_wa,
    output logic [31:0]  mem_wd,
    output logic [15:0]  mem_ra,
    input  logic [31:0]  mem_rd
);
    localparam logic [3:0] I = 4'd0, ISS = 4'd1, WT = 4'd2, SCA = 4'd3, SCD = 4'd4, COM = 4'd5, WRA = 4'd6, WRD = 4'd7,
                           WRI = 4'd8;
    // command phases
    localparam logic [1:0] PH_GATE = 2'd0, PH_NORM = 2'd1, PH_COMB = 2'd2;
    logic [3:0]  st;
    logic [1:0]  ph;
    logic [4:0]  c;                  // command index inside a phase (COMB: up to 31 experts)
    logic [15:0] L, B, SC, W, ID, R, Y, WT_, O, D, cp;
    logic [10:0] E;
    logic [4:0]  K;
    logic        md, nr;
    logic [10:0] e;                  // scan index
    logic [4:0]  j;                  // selected-expert index
    logic [MAXE-1:0] used;
    logic [10:0] best;
    logic        have;
    logic [31:0] bkey;
    logic [10:0] sel [0:31];
    logic [15:0] keyb;
    assign busy = (st != I);
    assign keyb = md ? 16'(R + 16'(E) + 16'd2) : R;

    function automatic logic [31:0] fkey(input logic [31:0] x);
        fkey = x[31] ? ~x : (x | 32'h80000000);
    endfunction

    // command of the current (phase, index)
    logic [4:0]  ncmd;
    always_comb begin
        m_op = 5'd0; m_len = '0; m_a = '0; m_b = '0; m_d = '0; m_s = '0;
        ncmd = 5'd0;
        case (ph)
            PH_GATE: if (!md) begin
                ncmd = 5'd6;
                case (c)
                    5'd0: begin m_op = 5'd12; m_len = 16'(E); m_a = L; m_d = 16'(R + 16'(E)); end
                    5'd1: begin m_op = 5'd15; m_len = 16'(E); m_a = L; m_d = R; m_s = 16'(R + 16'(E)); end
                    5'd2: begin m_op = 5'd4;  m_len = 16'(E); m_a = R; m_d = R; end
                    5'd3: begin m_op = 5'd11; m_len = 16'(E); m_a = R; m_d = 16'(R + 16'(E)); end
                    5'd4: begin m_op = 5'd9;  m_len = 16'd1; m_a = 16'(R + 16'(E)); m_d = 16'(R + 16'(E) + 16'd1); end
                    default: begin m_op = 5'd2; m_len = 16'(E); m_a = R; m_d = R; m_s = 16'(R + 16'(E) + 16'd1); end
                endcase
            end else begin
                ncmd = 5'd2;
                if (c == 5'd0) begin m_op = 5'd5; m_len = 16'(E); m_a = L; m_d = R; end
                else begin m_op = 5'd0; m_len = 16'(E); m_a = R; m_b = B; m_d = keyb; end
            end
            PH_NORM: begin
                ncmd = nr ? 5'd1 : 5'd4;
                case (nr ? 5'd3 : c)
                    5'd0: begin m_op = 5'd11; m_len = 16'(K); m_a = W; m_d = 16'(R + 16'(E)); end
                    5'd1: begin m_op = 5'd9;  m_len = 16'd1; m_a = 16'(R + 16'(E)); m_d = 16'(R + 16'(E) + 16'd1); end
                    5'd2: begin m_op = 5'd2;  m_len = 16'(K); m_a = W; m_d = W; m_s = 16'(R + 16'(E) + 16'd1); end
                    default: begin m_op = 5'd2; m_len = 16'(K); m_a = W; m_d = W; m_s = SC; end
                endcase
            end
            default: begin                                  // PH_COMB
                ncmd = 5'(K);
                if (c == 5'd0) begin m_op = 5'd2; m_len = D; m_a = Y; m_d = O; m_s = WT_; end
                else begin m_op = 5'd10; m_len = D; m_a = cp; m_b = O; m_d = O; m_s = 16'(WT_ + 16'(c)); end
            end
        endcase
    end

    // memory port
    always_comb begin
        mem_we = 1'b0; mem_wa = '0; mem_wd = '0; mem_ra = '0;
        case (st)
            SCA: mem_ra = 16'(keyb + 16'(e));
            WRA: mem_ra = 16'(R + 16'(sel[j]));                   // value = scr[id] in both modes
            WRD: begin mem_we = 1'b1; mem_wa = 16'(W + 16'(j)); mem_wd = mem_rd; end
            WRI: begin mem_we = 1'b1; mem_wa = 16'(ID + 16'(j)); mem_wd = 32'(sel[j]); end
            default: ;
        endcase
    end

    logic [10:0] e_q;                 // index of the key on mem_rd (read issued the cycle before)
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= I; ph <= PH_GATE; c <= '0; done <= 1'b0; err <= '0; m_valid <= 1'b0;
            L <= '0; B <= '0; SC <= '0; W <= '0; ID <= '0; R <= '0; Y <= '0; WT_ <= '0; O <= '0; D <= '0; cp <= '0;
            E <= '0; K <= '0; md <= 1'b0; nr <= 1'b0; e <= '0; e_q <= '0; j <= '0; used <= '0; best <= '0; have <= 1'b0;
            bkey <= '0;
            for (int t = 0; t < 32; t++) sel[t] <= '0;
        end else begin
            done <= 1'b0;
            case (st)
                I: if (start_route) begin
                    if (ne == 11'd0 || 32'(ne) > MAXE || kk == 5'd0 || 11'(kk) > ne) begin err <= 4'd10; done <= 1'b1; end
                    else begin
                        L <= logits; B <= bias; SC <= scale; W <= wout; ID <= idout; R <= scr; E <= ne; K <= kk;
                        md <= mode; nr <= no_renorm; ph <= PH_GATE; c <= '0; used <= '0; j <= '0; err <= '0;
                        m_valid <= 1'b1; st <= ISS;
                    end
                end else if (start_comb) begin
                    if (kk == 5'd0 || dd == 16'd0) begin err <= 4'd10; done <= 1'b1; end
                    else begin
                        Y <= y; WT_ <= wts; O <= out; D <= dd; K <= kk; cp <= 16'(y + dd); ph <= PH_COMB; c <= '0;
                        err <= '0; m_valid <= 1'b1; st <= ISS;
                    end
                end
                ISS: if (m_ready) begin m_valid <= 1'b0; st <= WT; end
                WT: if (m_done) begin
                    if (m_err) begin err <= m_code; done <= 1'b1; st <= I; end
                    else if (c + 5'd1 < ncmd) begin
                        if (ph == PH_COMB && c != 5'd0) cp <= 16'(cp + D);
                        c <= c + 5'd1; m_valid <= 1'b1; st <= ISS;
                    end else begin
                        c <= '0;
                        case (ph)
                            PH_GATE: begin e <= '0; have <= 1'b0; st <= SCA; end
                            PH_NORM: begin done <= 1'b1; st <= I; end
                            default: begin done <= 1'b1; st <= I; end
                        endcase
                    end
                end
                // ---- top-k scan: issue read of key[e]; compare the key read in the previous cycle
                SCA: begin e_q <= e; st <= SCD; end
                SCD: begin
                    if (!used[e_q[$clog2(MAXE)-1:0]] && (!have || fkey(mem_rd) > fkey(bkey))) begin
                        best <= e_q; bkey <= mem_rd; have <= 1'b1;
                    end
                    if (e + 11'd1 < E) begin e <= e + 11'd1; st <= SCA; end
                    else st <= COM;
                end
                COM: begin sel[j] <= best; used[best[$clog2(MAXE)-1:0]] <= 1'b1; st <= WRA; end
                WRA: st <= WRD;                                      // read value[sel[j]]
                WRD: st <= WRI;
                WRI: begin
                    if (j + 5'd1 < K) begin j <= j + 5'd1; e <= '0; have <= 1'b0; st <= SCA; end
                    else begin ph <= PH_NORM; c <= '0; m_valid <= 1'b1; st <= ISS; end
                end
                default: st <= I;
            endcase
        end
    end
endmodule
