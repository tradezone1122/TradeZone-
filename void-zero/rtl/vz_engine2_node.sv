// VOID ZERO RTL — Q6 / R2: mesh node agent of one engine2 (rtl/vz_engine2.sv) on the virtual-channel mesh
// (rtl/vz_mesh_vc.sv, V = 2). It turns request flits into engine host-port operations and produces response / data
// flits. Used by rtl/vz_multi_engine2.sv. HDL simulation (tests/test_rtl_multi_engine.py); no frequency claim.
//
// Flit (FW = 128): [127:124] dest x  [123:120] dest y  [119] VC  [118:115] cmd  [114:111] src x  [110:107] src y
//                  [106:96] tag  [95:64] addr  [63:32] d0  [31:0] d1
// Message classes (the deadlock-freedom argument, docs/VOID_ZERO_MULTI_ENGINE.md, tools/vz_mesh_cdg.py):
//   VC 1 = requests, in order per (source, destination):
//     1 WR    data memory[addr] = d1                       (refused while the engine runs: counted, still consumed)
//     2 IWL   instruction staging bits [63:0] = {d0, d1}
//     3 IWH   instruction memory[addr] = {d0, d1, staging}  (refused while running)
//     4 START start the engine at instruction addr[15:0] (R2 resident programs; 0 = the Q6 behaviour); DONE goes to the
//             requester (refused while running)
//     5 RD    -> RDATA (d1 = memory[addr], d0[0] = refused because running)
//     6 STAT  -> STATR (d0 = status, d1 = words received by WRD / WRD2, addr = engine cycles)
//     7 COPY  send memory[addr .. addr + n) as data flits to node (d1[31:28], d1[27:24]) at d0 ..; n = d1[23:0];
//             then COPYDONE to the requester (d0[0] = refused because running)
//    13 COPYM (R2) multicast COPY: the same words to every node i (i = y * X + x, i < 8) with bit i of d1[31:24] set;
//             each word is read ONCE and sent to every destination; n = d1[23:0]; one COPYDONE
//    14 WR2   (R2) data memory[addr] = d1, memory[addr + 1] = d0 (one cycle with WN = 2, two with WN = 1; refused
//             while running)
//   VC 0 = data / responses, ALWAYS consumed by every node in one cycle (never waits for anything):
//     8 WRD data memory[addr] = d1 (peer write from a COPY; refused while running: counted)   9 RDATA   10 STATR
//     11 DONE (d0 = {nonfinite, dma_err, qmv_err, err_code}, d1 = cycles)   12 COPYDONE
//    15 WRD2 (R2, only produced when WN = 2) memory[addr] = d1, memory[addr + 1] = d0, one cycle (the engine's 2-word
//             host write). A WRD2 reaching a WN = 1 node is a protocol error: the first word is written, `refused` and
//             `bad` count it.
// The agent waits (holds VC 1 ejection) only while it produces VC 0 flits (or for the second cycle of a WN = 1 WR2),
// and VC 0 is consumed unconditionally, so no dependency cycle exists: VC 0 depends on nothing, VC 1 depends only on
// VC 0. COPY / COPYM keep that structure: they only inject VC 0 flits.
//
// R2 copy pipeline: one memory read per cycle (WN words, the engine's wide read port h_rd / h_rd2 for WN = 2) into a
// CQ-entry queue, one flit per cycle out of it (per destination for COPYM). The Q6 agent needed 3 cycles per word.
module vz_engine2_node #(
    parameter int FW = 128,
    parameter int MX = 0,
    parameter int MY = 0,
    parameter int X  = 2,         // mesh width (COPYM node index -> coordinates)
    parameter int WN = 1,         // words per data flit: 1, or 2 (needs the engine's 2-word host port, DDW >= 64)
    parameter int CQ = 4          // copy queue depth (>= 3 covers the 2-cycle memory read latency at 1 read / cycle)
) (
    input  logic          clk,
    input  logic          rst_n,
    // mesh local port (router output -> agent, agent -> router input)
    input  logic          ej_valid,
    input  logic [FW-1:0] ej_flit,
    output logic [1:0]    ej_ready,
    output logic          inj_valid,
    output logic [FW-1:0] inj_flit,
    input  logic [1:0]    inj_ready,
    // engine host port
    output logic          imem_we,
    output logic [15:0]   imem_addr,
    output logic [127:0]  imem_data,
    output logic          h_we,
    output logic [31:0]   h_wa,
    output logic [31:0]   h_wd,
    output logic          h_w2,
    output logic [31:0]   h_wd2,
    output logic [31:0]   h_ra,
    input  logic [31:0]   h_rd,
    input  logic [31:0]   h_rd2,
    output logic          start,
    output logic [15:0]   start_pc,
    input  logic          busy,
    input  logic          done,
    input  logic [3:0]    err_code,
    input  logic [3:0]    qmv_err,
    input  logic [2:0]    dma_err,
    input  logic          nonfinite,
    input  logic [31:0]   cycles,
    // counters
    output logic [31:0]   rx_words,     // words received by WRD / WRD2 (written or refused)
    output logic [31:0]   refused,      // requests / data refused because the engine was running (+ protocol errors)
    output logic [31:0]   n_req,        // VC 1 requests consumed
    output logic [31:0]   bad           // WRD2 received with WN = 1 (protocol error)
);
    localparam logic [3:0] C_WR = 4'd1, C_IWL = 4'd2, C_IWH = 4'd3, C_START = 4'd4, C_RD = 4'd5, C_STAT = 4'd6,
                           C_COPY = 4'd7, C_WRD = 4'd8, C_RDATA = 4'd9, C_STATR = 4'd10, C_DONE = 4'd11,
                           C_CDONE = 4'd12, C_COPYM = 4'd13, C_WR2 = 4'd14, C_WRD2 = 4'd15;
    localparam logic [2:0] S_IDLE = 3'd0, S_RD1 = 3'd1, S_RD2 = 3'd2, S_RESP = 3'd3, S_CP = 3'd4, S_WR2 = 3'd5;
    localparam int QW = $clog2(CQ);
    logic [2:0]  st;
    logic [3:0]  e_cmd;
    logic        e_vc, run;
    logic [3:0]  e_sx, e_sy;
    assign e_vc  = ej_flit[119];
    assign e_cmd = ej_flit[118:115];
    assign e_sx  = ej_flit[114:111];
    assign e_sy  = ej_flit[110:107];
    assign run   = busy || start;

    logic        done_pend;
    logic [3:0]  ds_x, ds_y;                    // START requester (DONE destination)
    logic [3:0]  rq_x, rq_y;                    // current request's source
    logic [10:0] rq_tag;
    logic [31:0] rq_addr, wr2_a, wr2_d;
    logic [63:0] stage;

    // ---------------- copy state
    logic [31:0] cp_dst0;                       // first destination address (COPYDONE addr field)
    logic [31:0] rd_src, rd_dst;
    logic [23:0] rd_left;
    logic        cp_ref, cp_single;
    logic [3:0]  cp_x, cp_y;
    logic [7:0]  cp_mask, em_rem;
    logic        p1_v, p2_v;                    // memory read pipeline (data valid when p2_v)
    logic [31:0] p1_dst, p2_dst;
    logic        p1_c2, p2_c2;                  // two words
    logic [31:0] q_dst [0:CQ-1];
    logic [31:0] q_w0 [0:CQ-1], q_w1 [0:CQ-1];
    logic        q_c2 [0:CQ-1];
    logic [QW-1:0] q_hd, q_tl;
    logic [QW:0] q_cnt;
    logic        rd_go, em_go, q_pop, cp_fin;
    logic [7:0]  em_low;
    logic [2:0]  em_idx;
    logic [3:0]  em_x, em_y;

    // VC 0 is always accepted; VC 1 only when idle with nothing to send
    assign ej_ready = {st == S_IDLE && !done_pend && !inj_valid, 1'b1};

    function automatic logic [FW-1:0] mk(input logic [3:0] dx, input logic [3:0] dy, input logic [3:0] cmd,
                                         input logic [10:0] tag, input logic [31:0] a, input logic [31:0] d0,
                                         input logic [31:0] d1);
        mk = {dx, dy, 1'b0, cmd, 4'(MX), 4'(MY), tag, a, d0, d1};
    endfunction

    // copy: read when the queue (incl. reads in flight) has room; emit when the head can be injected
    always_comb begin
        rd_go  = st == S_CP && !cp_ref && rd_left != 24'd0 && (32'(q_cnt) + 32'(p1_v) + 32'(p2_v)) < CQ;
        em_go  = st == S_CP && q_cnt != '0 && (!inj_valid || inj_ready[0]);
        em_low = em_rem & (~em_rem + 8'd1);
        em_idx = '0;
        for (int i = 7; i >= 0; i--) if (em_low[i]) em_idx = 3'(i);
        em_x = cp_single ? cp_x : 4'(32'(em_idx) % X);
        em_y = cp_single ? cp_y : 4'(32'(em_idx) / X);
        q_pop  = em_go && (cp_single || (em_rem & ~em_low) == 8'd0);
        cp_fin = st == S_CP && (cp_ref || (rd_left == 24'd0 && !p1_v && !p2_v && q_cnt == '0));
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; inj_valid <= 1'b0; inj_flit <= '0; imem_we <= 1'b0; imem_addr <= '0; imem_data <= '0;
            h_we <= 1'b0; h_wa <= '0; h_wd <= '0; h_w2 <= 1'b0; h_wd2 <= '0; h_ra <= '0; start <= 1'b0;
            start_pc <= '0; done_pend <= 1'b0; ds_x <= '0; ds_y <= '0; rq_x <= '0; rq_y <= '0; rq_tag <= '0;
            rq_addr <= '0; wr2_a <= '0; wr2_d <= '0; stage <= '0; rx_words <= '0; refused <= '0; n_req <= '0;
            bad <= '0; cp_dst0 <= '0; rd_src <= '0; rd_dst <= '0; rd_left <= '0; cp_ref <= 1'b0; cp_single <= 1'b0;
            cp_x <= '0; cp_y <= '0; cp_mask <= '0; em_rem <= '0; p1_v <= 1'b0; p2_v <= 1'b0; p1_dst <= '0;
            p2_dst <= '0; p1_c2 <= 1'b0; p2_c2 <= 1'b0; q_hd <= '0; q_tl <= '0; q_cnt <= '0;
            for (int i = 0; i < CQ; i++) begin q_dst[i] <= '0; q_w0[i] <= '0; q_w1[i] <= '0; q_c2[i] <= 1'b0; end
        end else begin
            imem_we <= 1'b0; h_we <= 1'b0; h_w2 <= 1'b0; start <= 1'b0;
            if (done) done_pend <= 1'b1;
            if (inj_valid && inj_ready[0]) inj_valid <= 1'b0;          // the agent injects on VC 0 only
            // ---- VC 0: always consumed in one cycle (WRD / WRD2 act; responses addressed to an engine are ignored)
            if (ej_valid && !e_vc && (e_cmd == C_WRD || e_cmd == C_WRD2)) begin
                rx_words <= rx_words + ((e_cmd == C_WRD2) ? 32'd2 : 32'd1);
                if (e_cmd == C_WRD2 && WN < 2) begin bad <= bad + 32'd1; refused <= refused + 32'd1; end
                if (run) refused <= refused + 32'd1;
                else begin
                    h_we <= 1'b1; h_wa <= ej_flit[95:64]; h_wd <= ej_flit[31:0];
                    h_w2 <= e_cmd == C_WRD2 && WN >= 2; h_wd2 <= ej_flit[63:32];
                end
            end
            // ---- copy read pipeline (memory data valid 2 cycles after the read address is registered)
            p1_v <= rd_go; p2_v <= p1_v; p2_dst <= p1_dst; p2_c2 <= p1_c2;
            if (rd_go) begin
                h_ra <= rd_src; p1_dst <= rd_dst; p1_c2 <= WN >= 2 && rd_left >= 24'd2;
                if (WN >= 2 && rd_left >= 24'd2) begin
                    rd_src <= rd_src + 32'd2; rd_dst <= rd_dst + 32'd2; rd_left <= rd_left - 24'd2;
                end else begin
                    rd_src <= rd_src + 32'd1; rd_dst <= rd_dst + 32'd1; rd_left <= rd_left - 24'd1;
                end
            end
            if (p2_v) begin
                q_dst[q_tl] <= p2_dst; q_w0[q_tl] <= h_rd; q_w1[q_tl] <= h_rd2; q_c2[q_tl] <= p2_c2;
                q_tl <= QW'(32'(q_tl) + 1 == CQ ? 0 : 32'(q_tl) + 1);
            end
            if (q_pop) q_hd <= QW'(32'(q_hd) + 1 == CQ ? 0 : 32'(q_hd) + 1);
            q_cnt <= q_cnt + (p2_v ? 1'b1 : 1'b0) - (q_pop ? 1'b1 : 1'b0);
            if (em_go) begin
                inj_valid <= 1'b1;
                inj_flit  <= q_c2[q_hd] ? mk(em_x, em_y, C_WRD2, rq_tag, q_dst[q_hd], q_w1[q_hd], q_w0[q_hd])
                                        : mk(em_x, em_y, C_WRD, rq_tag, q_dst[q_hd], '0, q_w0[q_hd]);
                em_rem <= q_pop ? cp_mask : (em_rem & ~em_low);
            end
            case (st)
                S_IDLE:
                    if (done_pend && !inj_valid) begin
                        done_pend <= 1'b0;
                        inj_valid <= 1'b1;
                        inj_flit  <= mk(ds_x, ds_y, C_DONE, '0, '0, {19'b0, nonfinite, 1'b0, dma_err, qmv_err, err_code},
                                        cycles);
                    end else if (ej_valid && e_vc && ej_ready[1]) begin
                        n_req <= n_req + 32'd1;
                        rq_x <= e_sx; rq_y <= e_sy; rq_tag <= ej_flit[106:96]; rq_addr <= ej_flit[95:64];
                        case (e_cmd)
                            C_WR:  if (run) refused <= refused + 32'd1;
                                   else begin h_we <= 1'b1; h_wa <= ej_flit[95:64]; h_wd <= ej_flit[31:0]; end
                            C_WR2: if (run) refused <= refused + 32'd1;
                                   else if (WN >= 2) begin
                                       h_we <= 1'b1; h_w2 <= 1'b1; h_wa <= ej_flit[95:64]; h_wd <= ej_flit[31:0];
                                       h_wd2 <= ej_flit[63:32];
                                   end else begin
                                       h_we <= 1'b1; h_wa <= ej_flit[95:64]; h_wd <= ej_flit[31:0];
                                       wr2_a <= ej_flit[95:64] + 32'd1; wr2_d <= ej_flit[63:32]; st <= S_WR2;
                                   end
                            C_IWL: stage <= ej_flit[63:0];
                            C_IWH: if (run) refused <= refused + 32'd1;
                                   else begin imem_we <= 1'b1; imem_addr <= ej_flit[79:64];
                                              imem_data <= {ej_flit[63:0], stage}; end
                            C_START: if (run) refused <= refused + 32'd1;
                                     else begin start <= 1'b1; start_pc <= ej_flit[79:64]; ds_x <= e_sx; ds_y <= e_sy; end
                            C_RD: if (run) begin
                                      refused <= refused + 32'd1; inj_valid <= 1'b1; st <= S_RESP;
                                      inj_flit <= mk(e_sx, e_sy, C_RDATA, ej_flit[106:96], ej_flit[95:64], 32'd1, '0);
                                  end else begin h_ra <= ej_flit[95:64]; st <= S_RD1; end
                            C_STAT: begin
                                inj_valid <= 1'b1; st <= S_RESP;
                                inj_flit <= mk(e_sx, e_sy, C_STATR, ej_flit[106:96], cycles,
                                               {15'b0, refused[3:0], run, nonfinite, dma_err, qmv_err, err_code}, rx_words);
                            end
                            C_COPY, C_COPYM: begin
                                rd_src <= ej_flit[95:64]; rd_dst <= ej_flit[63:32]; cp_dst0 <= ej_flit[63:32];
                                cp_x <= ej_flit[31:28]; cp_y <= ej_flit[27:24]; cp_mask <= ej_flit[31:24];
                                em_rem <= ej_flit[31:24]; cp_single <= e_cmd == C_COPY;
                                rd_left <= (run || (e_cmd == C_COPYM && ej_flit[31:24] == 8'd0)) ? 24'd0 : ej_flit[23:0];
                                cp_ref <= run;
                                if (run) refused <= refused + 32'd1;
                                st <= S_CP;
                            end
                            default: ;                                 // unknown request: consumed, no effect
                        endcase
                    end
                S_RD1: st <= S_RD2;                                    // engine memory read latency (as vz_engine2_axi)
                S_RD2: begin
                    inj_valid <= 1'b1; st <= S_RESP;
                    inj_flit <= mk(rq_x, rq_y, C_RDATA, rq_tag, rq_addr, '0, h_rd);
                end
                S_RESP: if (!inj_valid || inj_ready[0]) st <= S_IDLE;
                S_WR2:                                                 // WN = 1: second word of a WR2 (a VC 0 data
                    if (!(ej_valid && !e_vc && (e_cmd == C_WRD || e_cmd == C_WRD2))) begin  // write has the port first)
                        if (run) refused <= refused + 32'd1;
                        else begin h_we <= 1'b1; h_wa <= wr2_a; h_wd <= wr2_d; end
                        st <= S_IDLE;
                    end
                S_CP:
                    if (cp_fin && !em_go && (!inj_valid || inj_ready[0])) begin   // all sent (or refused): COPYDONE
                        inj_valid <= 1'b1; st <= S_RESP;
                        inj_flit <= mk(rq_x, rq_y, C_CDONE, rq_tag, cp_dst0, {31'b0, cp_ref}, '0);
                    end
                default: st <= S_IDLE;
            endcase
        end
    end

`ifdef FORMAL
    // R2 formal (rtl/formal/fv_node.ys, k-induction, any engine / mesh behaviour): the properties the deadlock-freedom
    // argument relies on, and the copy pipeline's bookkeeping.
    logic f_past = 1'b0;
    always_ff @(posedge clk) f_past <= 1'b1;
    always_comb if (rst_n && f_past) begin
        assert (ej_ready[0]);                                   // VC 0 is always consumed
        if (inj_valid) assert (!inj_flit[119]);                 // the agent only injects VC 0 (responses / data)
        if (ej_ready[1]) assert (st == S_IDLE && !inj_valid);   // a request is taken only when nothing is pending
        assert (st <= S_WR2);
        assert (32'(q_cnt) + 32'(p1_v) + 32'(p2_v) <= CQ);      // the copy queue never overflows
        if (p1_v || p2_v || q_cnt != '0) assert (st == S_CP);   // copy state exists only during a copy
        if (h_w2) assert (h_we && WN >= 2);                     // two-word writes only on a two-word engine port
    end
`endif
endmodule
