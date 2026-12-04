// VOID ZERO RTL — H5 MoE engine: router post-processing (gating + top-k selection) and the weighted combine of the
// selected experts' outputs, driving the VPU (bit-exact model: tools/vz_vpu.py moe_route / moe_combine).
//
// ROUTE (start_route): E <= MAXE (default 1024) router logits at `logits`, 1 <= k <= 31, k <= E
//   mode 0: p = softmax(logits) (MAX/SUBS/EXP/SUM/RECIP/SCALE), key = value = p           (OLMoE, Qwen-MoE)
//   mode 1: s = sigmoid(logits); key = s + bias (selection only), value = s                (DeepSeek-V3 / Kimi style)
//   top-k: k scans over the E keys with a strict '>' in ascending order (ties -> lowest expert index), using an
//   E-bit "already selected" mask; cost 2 cycles per key per selected expert (2*E*k: a bottleneck for large E,
//   see docs/ARCHITECTURE_REVIEW.md); total order on fp32 bit patterns (as the VPU MAX).
//   PTOPK = 1 (default, A3): streaming parallel top-k instead of the k scans. One key is read per cycle and inserted
//   into a 32-entry queue kept sorted by key (descending) with all 32 comparisons in parallel (a data-independent
//   insertion network: fixed cost E + 1 cycles for any data). A strict '>' places a key after equal keys already in
//   the queue, so ties keep the lowest expert index first: the selected ids AND their order are identical to the
//   scan (the scan picks the first maximum each round). PTOPK = 0 keeps the original scan.
//   weights[j] = value[id_j]  -> wout ; ids (uint32) -> idout ; renorm (unless no_renorm): w /= sum(w);
//   finally w *= mem[scale] (routed scaling factor; 1.0 for none).   scratch: 2E + 2 words at scr.
//   FSIG = 1 (A3 fused sigmoid, mode 1 with PTOPK = 1 only): no VPU gating commands. Each cycle reads logit[e] (port 0)
//   and bias[e] (mem_rd2, the VPU's second idle read port) and feeds a fully pipelined copy of the VPU SIGMOID
//   microprogram (one stage per micro-op, the same ROM words and the same micro-op ALU, rtl/vz_ualu.svh: bit-identical
//   to the VPU by construction) followed by the key add (s + bias, the VPU ADD). The streaming top-k then takes one key
//   per cycle from the pipeline and keeps each entry's value s in the queue. Same ids, order and weights as FSIG = 0;
//   difference: the scratch words scr[0 .. E-1] (sigmoid) and scr[E+2 .. 2E+1] (keys) are NOT written (only the
//   renorm words scr[E], scr[E+1]). nonfinite: set when a fused s or key is Inf / NaN (as a VPU store would), cleared by
//   nf_clr. Cost: E + depth + a few cycles instead of the VPU's SIGMOID + ADD passes.
// COMB (start_comb): out = sum_j w[j] * Y_j, Y_j at y + j*D (expert outputs, from QMV tiles): SCALE, then AXPY.
// The expert FFNs themselves are QMV work (rtl/vz_tile.sv / vz_qmv_lane.sv / vz_q8_lane.sv), not this engine.
// Errors: E = 0, E > MAXE, k = 0, k > E (ROUTE) or k = 0 / D = 0 (COMB) -> err 10; VPU errors are passed on.
module vz_moe #(
    parameter int MAXE = 1024,
    parameter int PTOPK = 1,
    parameter int FSIG = 0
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
    input  logic [31:0]  mem_rd,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [31:0]  mem_rd2,     // word at mem_wa, the cycle after (FSIG: bias[e]); unused when FSIG = 0
    /* verilator lint_on UNUSEDSIGNAL */
    output logic         nonfinite,
    input  logic         nf_clr
);
`include "vz_fp32.svh"
`include "vz_vpu_ucode.svh"
`include "vz_ualu.svh"
    localparam logic [3:0] I = 4'd0, ISS = 4'd1, WT = 4'd2, SCA = 4'd3, SCD = 4'd4, COM = 4'd5, WRA = 4'd6, WRD = 4'd7,
                           WRI = 4'd8, STR = 4'd9, DRN = 4'd10;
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
    logic        fz;                 // A3: this ROUTE runs the fused sigmoid stream
    logic [31:0] selv [0:31];        // A3: values of the selected experts (fused)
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
            STR: if (fz) begin mem_ra = 16'(L + 16'(e)); mem_wa = 16'(B + 16'(e)); end   // logit, bias (read, no write)
                 else mem_ra = 16'(keyb + 16'(e));
            WRA: mem_ra = 16'(R + 16'(sel[j]));                   // value = scr[id] in both modes
            WRD: begin mem_we = 1'b1; mem_wa = 16'(W + 16'(j)); mem_wd = fz ? selv[j] : mem_rd; end
            WRI: begin mem_we = 1'b1; mem_wa = 16'(ID + 16'(j)); mem_wd = 32'(sel[j]); end
            default: ;
        endcase
    end

    logic [10:0] e_q;                 // index of the key on mem_rd (read issued the cycle before)
    // ---- streaming top-k queue (PTOPK): entry 0 = largest key. gt[i]: the incoming key goes at or before entry i.
    // Because the queue is sorted, gt is 0...0 1...1; entry i takes the incoming key if it is the first 1, its upper
    // neighbour's content if both are 1, and keeps its own otherwise (the last entry falls off).
    logic [31:0] qk [0:31];           // fkey() of the stored keys
    logic [10:0] qi [0:31];
    logic [31:0] qv;
    logic        inv;                 // mem_rd holds key[e_q] this cycle (read issued in STR)
    logic [31:0] fin;
    logic [31:0] gt;
    logic [31:0] nk [0:31];
    logic [10:0] ni [0:31];
    logic [31:0] nv;
    // ---- A3 fused sigmoid pipeline (FSIG): stage s applies micro-op SB + s to its copy of the 16 registers
    localparam int SB = 34;                                    // uentry(SIGMOID), checked below
    function automatic integer sig_len(input integer s0);     // micro-ops before END (plain form for Yosys)
        integer n;
        begin
            sig_len = 0;
            for (n = 0; n < 64; n = n + 1)
                if (sig_len == n && (urom(9'(s0 + n)) >> 16) != 20'hF) sig_len = n + 1;
        end
    endfunction
    localparam int NS = (FSIG != 0) ? sig_len(SB) : 1;
    /* verilator lint_off UNUSEDSIGNAL */                      // pipeline registers: used only when FSIG != 0
    logic [31:0] PR [0:NS][0:15];
    logic [31:0] PB [0:NS];
    logic [10:0] PI [0:NS];
    logic        PV [0:NS];
    /* verilator lint_on UNUSEDSIGNAL */
    logic [31:0] fk, fs;                                       // key / value leaving the pipeline
    logic [10:0] fi;
    logic        fv, pipe_busy;
    logic [31:0] ins_k, ins_s;
    logic [10:0] ins_i;
    logic        ins_v;
    logic [31:0] qs [0:31];
    logic [31:0] ns_ [0:31];
    generate if (FSIG != 0) begin : g_fsig
`ifndef SYNTHESIS
        initial if (uentry(5'd5) != 9'(SB)) $fatal(1, "vz_moe FSIG: SIGMOID microcode entry moved (regenerate SB)");
`endif
        genvar gs;
        for (gs = 0; gs < NS; gs++) begin : g_st
            localparam logic [19:0] UWD = urom(9'(SB + gs));
            logic [31:0] A, Bv, SY;
            assign A  = UWD[11] ? ucon(UWD[10:6]) : PR[gs][UWD[9:6]];
            assign Bv = UWD[5] ? ucon(UWD[4:0]) : PR[gs][UWD[3:0]];
            assign SY = ua_alu(UWD[19:16], A, Bv);
            always_ff @(posedge clk or negedge rst_n)
                if (!rst_n) PV[gs+1] <= 1'b0;
                else begin
                    PV[gs+1] <= PV[gs]; PB[gs+1] <= PB[gs]; PI[gs+1] <= PI[gs];
                    for (int r = 0; r < 16; r++) PR[gs+1][r] <= (4'(r) == UWD[15:12]) ? SY : PR[gs][r];
                end
        end
        always_ff @(posedge clk or negedge rst_n)
            if (!rst_n) begin PV[0] <= 1'b0; fv <= 1'b0; fk <= '0; fs <= '0; fi <= '0; end
            else begin
                PV[0] <= inv && fz; PB[0] <= mem_rd2; PI[0] <= e_q;
                for (int r = 0; r < 16; r++) PR[0][r] <= (r == 0) ? mem_rd : 32'h0;
                fv <= PV[NS]; fs <= PR[NS][3]; fk <= fp_add(PR[NS][3], PB[NS]); fi <= PI[NS];
            end
        always_comb begin
            pipe_busy = fv;
            for (int t = 0; t <= NS; t++) if (PV[t]) pipe_busy = 1'b1;
        end
    end else begin : g_nofsig
        assign fv = 1'b0; assign fk = '0; assign fs = '0; assign fi = '0; assign pipe_busy = 1'b0;
    end endgenerate
    assign ins_v = fz ? fv : inv;
    assign ins_k = fz ? fk : mem_rd;
    assign ins_s = fz ? fs : 32'h0;
    assign ins_i = fz ? fi : e_q;
    assign fin = fkey(ins_k);
    genvar gq;
    generate for (gq = 0; gq < 32; gq++) begin : g_q
        assign gt[gq] = !qv[gq] || (fin > qk[gq]);
        if (gq == 0) begin : g_first
            assign nk[gq] = gt[gq] ? fin : qk[gq];
            assign ni[gq] = gt[gq] ? ins_i : qi[gq];
            assign ns_[gq] = gt[gq] ? ins_s : qs[gq];
            assign nv[gq] = gt[gq] ? 1'b1 : qv[gq];
        end else begin : g_rest
            assign nk[gq] = !gt[gq] ? qk[gq] : (gt[gq-1] ? qk[gq-1] : fin);
            assign ni[gq] = !gt[gq] ? qi[gq] : (gt[gq-1] ? qi[gq-1] : ins_i);
            assign ns_[gq] = !gt[gq] ? qs[gq] : (gt[gq-1] ? qs[gq-1] : ins_s);
            assign nv[gq] = !gt[gq] ? qv[gq] : (gt[gq-1] ? qv[gq-1] : 1'b1);
        end
    end endgenerate
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= I; ph <= PH_GATE; c <= '0; done <= 1'b0; err <= '0; m_valid <= 1'b0;
            L <= '0; B <= '0; SC <= '0; W <= '0; ID <= '0; R <= '0; Y <= '0; WT_ <= '0; O <= '0; D <= '0; cp <= '0;
            E <= '0; K <= '0; md <= 1'b0; nr <= 1'b0; e <= '0; e_q <= '0; j <= '0; used <= '0; best <= '0; have <= 1'b0;
            bkey <= '0;
            for (int t = 0; t < 32; t++) begin sel[t] <= '0; qk[t] <= '0; qi[t] <= '0; qs[t] <= '0; selv[t] <= '0; end
            qv <= '0; inv <= 1'b0; fz <= 1'b0; nonfinite <= 1'b0;
        end else begin
            done <= 1'b0;
            inv <= (st == STR);
            if (ins_v) for (int t = 0; t < 32; t++) begin qk[t] <= nk[t]; qi[t] <= ni[t]; qs[t] <= ns_[t]; qv[t] <= nv[t]; end
            if (nf_clr) nonfinite <= 1'b0;
            else if (fv && (fs[30:23] == 8'hFF || fk[30:23] == 8'hFF)) nonfinite <= 1'b1;
            case (st)
                I: if (start_route) begin
                    if (ne == 11'd0 || 32'(ne) > MAXE || kk == 5'd0 || 11'(kk) > ne) begin err <= 4'd10; done <= 1'b1; end
                    else begin
                        L <= logits; B <= bias; SC <= scale; W <= wout; ID <= idout; R <= scr; E <= ne; K <= kk;
                        md <= mode; nr <= no_renorm; ph <= PH_GATE; c <= '0; used <= '0; j <= '0; err <= '0;
                        fz <= (FSIG != 0) && (PTOPK != 0) && mode;
                        if ((FSIG != 0) && (PTOPK != 0) && mode) begin e <= '0; have <= 1'b0; qv <= '0; st <= STR; end
                        else begin m_valid <= 1'b1; st <= ISS; end
                    end
                end else if (start_comb) begin
                    if (kk == 5'd0 || dd == 16'd0) begin err <= 4'd10; done <= 1'b1; end
                    else begin
                        fz <= 1'b0;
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
                            PH_GATE: begin e <= '0; have <= 1'b0; qv <= '0; st <= (PTOPK != 0) ? STR : SCA; end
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
                // ---- streaming top-k: one key read per cycle, inserted the next cycle (above); DRN inserts the last
                STR: begin e_q <= e; if (e + 11'd1 < E) e <= e + 11'd1; else st <= DRN; end
                DRN: if (!fz || (!inv && !pipe_busy)) st <= COM;     // fused: wait until the pipeline has drained
                COM: if (PTOPK != 0) begin
                    for (int t = 0; t < 32; t++) begin sel[t] <= qi[t]; selv[t] <= qs[t]; end
                    j <= '0; st <= WRA;
                end else begin sel[j] <= best; used[best[$clog2(MAXE)-1:0]] <= 1'b1; st <= WRA; end
                WRA: st <= WRD;                                      // read value[sel[j]]
                WRD: st <= WRI;
                WRI: begin
                    if (j + 5'd1 < K) begin
                        j <= j + 5'd1; e <= '0; have <= 1'b0;
                        st <= (PTOPK != 0) ? WRA : SCA;     // PTOPK: all ids known; write the next one
                    end
                    else begin ph <= PH_NORM; c <= '0; m_valid <= 1'b1; st <= ISS; end
                end
                default: st <= I;
            endcase
        end
    end
`ifdef FORMAL
    // R8 formal (rtl/formal/fv_moe_topk.ys): the streaming top-k queue (PTOPK = 1, FSIG = 0) for ANY key values on the
    // memory read port and ANY VPU behaviour (m_ready / m_done / m_err are free inputs). Ghost: the largest key that has
    // ever fallen off the end of the queue since the queue was last cleared.
    logic        f_drop;
    logic [31:0] f_dmax;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin f_drop <= 1'b0; f_dmax <= '0; end
        else if (st == I || st == ISS || st == WT) begin f_drop <= 1'b0; f_dmax <= '0; end   // queue cleared on leaving
        else if (ins_v && qv[31]) begin
            f_drop <= 1'b1;
            if (!f_drop || (gt[31] ? qk[31] : fin) > f_dmax) f_dmax <= gt[31] ? qk[31] : fin;
        end
    always_comb if (rst_n && PTOPK != 0 && FSIG == 0) begin
        assert (!fz);
        for (int t = 0; t < 31; t++) begin
            if (qv[t + 1]) assert (qv[t]);                                  // valid entries form a prefix
            if (qv[t + 1]) assert (qk[t] >= qk[t + 1]);                     // sorted, largest first
            if (qv[t + 1] && qk[t] == qk[t + 1]) assert (qi[t] < qi[t + 1]); // ties: lower expert id first (= scan)
        end
        if (f_drop) assert (qv[31] && f_dmax <= qk[31]);                    // nothing dropped beats a kept key
        // helper invariants (ids are inserted in increasing order)
        for (int t = 0; t < 32; t++) begin
            if (inv && qv[t]) assert (qi[t] < e_q);
            if (st == STR && qv[t]) assert (qi[t] < e);
        end
        if (st == STR && inv) assert (32'(e_q) + 32'd1 == 32'(e));
        if (st == STR) assert (e < E && E <= 11'(MAXE));
        if (st == DRN && inv) assert (32'(e_q) + 32'd1 == 32'(E));
        if (st == DRN && !inv) for (int t = 0; t < 32; t++) if (qv[t]) assert (32'(qi[t]) + 32'd1 <= 32'(E));
        if (st == I || st == ISS || st == WT) assert (!inv);
        if (st != I && ph == PH_GATE) assert (E != 11'd0 && E <= 11'(MAXE));    // set and checked at start_route
        if (st == STR || st == DRN || st == COM || st == WRA || st == WRD || st == WRI) assert (ph == PH_GATE);
        if (st == DRN || st == COM) assert (!f_drop || qv[31]);
        if (st == SCA || st == SCD || 32'(st) > 32'(DRN)) assert (0);        // PTOPK = 1: scan states unreachable
    end
`endif
endmodule
