// VOID ZERO RTL — A5: QMV unit. y = W x for a Q4G64 matrix in EXTERNAL memory and fp32 vectors in the on-chip data
// memory (the SIMD VPU memory), driven by a descriptor. Contains: the activation quantiser (exactly src/vz_qgemm.c
// quant_act), a weight fetcher (AXI4 read master, 256-bit, INCR bursts of <= 16 beats, never crossing 4 KB, up to OUTS
// bursts outstanding) and a compute tile with the on-chip fp32 epilogue (rtl/vz_tile.sv EPI = 1; results bit-exact
// with tools/vz_hdl.py epilogue_ref and with src/vz_fpga.c).
//
// Descriptor (11 words in the data memory, 32-bit word / byte addresses):
//   0 codes  byte address of the codes, 32 B per (row, group), row-major [M][G]; byte j = code j | code j+32 << 4
//   1 meta   byte address of the scale / min pairs, 4 B per (row, group): f16 scale | f16 min << 16, row-major
//   2 M      rows            3 K   columns (multiple of 64, K / 64 <= 2^ACT_AW)
//   4 x      word address of the fp32 input (K words)     5 y   word address of the fp32 output (M words)
//   6 idx    word address of an expert index (0xFFFFFFFF = none): codes += idx * cstride, meta += idx * mstride
//   7 cstride, 8 mstride (bytes)
//   9 flags  bit 0: reuse the activations already quantised in the tile (same x as the previous QMV)
//            bit 1: MXFP4 weights (MXF = 1 builds only, else error 1): codes = 64 E2M1 codes per (row, group) in the
//            same 32-byte layout, meta = E8M0 scale of block 0 | block 1 << 8 (rtl/vz_tile.sv OP_QMVX)
//   10 blk   rows per tile pass (multiple of LANES; (blk / LANES) * G <= 2^BANK_AW, blk / LANES <= 2^OUT_AW)
// Errors (err, done pulses): 1 geometry (M, K, blk), 2 alignment (codes / meta not beat aligned, or with an expert
//   index cstride / mstride not beat aligned), 3 AXI SLVERR /
//   DECERR, 4 tile error. Memory port: one word per cycle, read latency 1 (the VPU is idle while this unit runs).
// MW (P2): weight-meta write width into the tile (rtl/vz_tile.sv MW). 1 = one meta entry per cycle (8 cycles per
// 32-byte meta beat, the original behaviour); 8 = one write per (beat, row) segment: a beat of 8 entries costs 1 cycle,
// or 2-3 when it spans rows (G not a multiple of 8). Results are identical; only the cycle count changes.
// WDW (P2): weight-port data width, 256 (default, the original unit) or 512. With 512 a beat carries two code entries
// (written as one pair when both are in the same row: rtl/vz_tile.sv CW = 2) or 16 meta entries; bursts are 64-byte
// beats (arsize 6, never across 4 KB), and codes / meta must be 64-byte aligned (error 2). Results are identical.
// HDL simulation only: cycles are reported, no clock frequency or bandwidth is claimed.
/* verilator lint_off UNUSEDSIGNAL */
module vz_qmv_unit #(
    parameter int LANES   = 16,
    parameter int BANK_AW = 12,
    parameter int ACT_AW  = 5,
    parameter int OUT_AW  = 8,
    parameter int OUTS    = 4,
    parameter int MW      = 1,
    parameter int WDW     = 256,
    parameter int MXF     = 0,        // 1: MXFP4 (flags bit 1) supported
    parameter int MEM     = 0,        // tile memory implementation (rtl/vz_tile.sv MEM): 0 flip-flops (default), 1 SRAM
    // DIVW (VZP-1 timing): 0 = s = mx / 127 and inv = 1 / s are taken in the cycle after the group is read (two chained
    // combinational fp32 dividers in one clock, the original behaviour). DIVW > 0: the unit waits DIVW cycles in
    // state S_DIV with mx unchanged and loads sxv / inv at the end, so STA may treat mx -> sxv / inv as a
    // (DIVW + 1)-cycle path (hardware/void_zero_processor/physical/vzp1.sdc). Results identical; +DIVW cycles per group.
    parameter int DIVW    = 0
                                      // macros, 2 hybrid; MEM != 0 needs MW = 1 and WDW = 256
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          start,
    input  logic [31:0]   desc,
    output logic          busy,
    output logic          done,
    output logic [3:0]    err,
    // data memory port
    output logic          mem_we,
    output logic [31:0]   mem_wa,
    output logic [31:0]   mem_wd,
    output logic [31:0]   mem_ra,
    input  logic [31:0]   mem_rd,
    // AXI4 read master (weights)
    output logic [31:0]   m_araddr,
    output logic [7:0]    m_arlen,
    output logic [2:0]    m_arsize,
    output logic [1:0]    m_arburst,
    output logic          m_arvalid,
    input  logic          m_arready,
    input  logic [WDW-1:0] m_rdata,
    input  logic [1:0]    m_rresp,
    input  logic          m_rlast,
    input  logic          m_rvalid,
    output logic          m_rready,
    // statistics
    output logic [31:0]   n_beats,
    output logic [31:0]   max_outstanding,
    output logic [31:0]   tile_cycles,
    // memory test bus (VZP-1 MBIST; rtl/vz_tile.sv tst_i / tst_o, MEM != 0 only); tie tst_i to 0 when unused
    input  logic [15:0]   tst_i,
    output logic          tst_o
);
`include "vz_fp32.svh"
`include "vz_fpdiv.svh"
    localparam int LB = $clog2(LANES);
    localparam int BB  = WDW / 8;                 // bytes per beat
    localparam int BS  = $clog2(BB);              // arsize
    localparam int CPB = WDW / 256;               // code entries per beat
    localparam int EPB = WDW / 32;                // meta entries per beat
    localparam logic [3:0] S_I = 4'd0, S_DESC = 4'd1, S_CHK = 4'd2, S_IDX = 4'd3, S_IDX2 = 4'd4, S_ARD = 4'd5,
                           S_AQ = 4'd6, S_AW = 4'd7, S_WC = 4'd8, S_WM = 4'd9, S_QMV = 4'd10, S_QWT = 4'd11,
                           S_RES = 4'd12, S_DONE = 4'd13, S_DIV = 4'd14;
    logic [7:0] dc;                  // S_DIV wait counter (DIVW > 0)
    assign m_arsize = 3'(BS); assign m_arburst = 2'd1;

    logic [3:0]  st;
    logic [31:0] P [0:10];
    logic [3:0]  ri;
    logic        rv;
    logic [31:0] cb, mb, M, G, r0, nb, id;
    assign busy = (st != S_I);

    // ---------------------------------------------------------------- tile (EPI = 1)
    logic         t_wv, t_sel, t_meta, t_cv, t_cr, t_busy, t_done;
    logic [15:0]  t_wa, t_ra, t_rows;
    logic [511:0] t_wd;
    logic [3:0]   t_wn;
    logic [3:0]   t_err;
    logic [31:0]  t_perf;
    logic signed [31:0] t_rd;
    vz_tile #(.EPI(1), .LANES(LANES), .BANK_AW(BANK_AW), .ACT_AW(ACT_AW), .OUT_AW(OUT_AW), .MW(MW), .CW(WDW / 256), .MXF(MXF),
             .MEM(MEM)) tile(
        .clk(clk), .rst_n(rst_n), .stall(1'b0), .wr_valid(t_wv), .wr_sel(t_sel), .wr_meta(t_meta), .wr_addr(t_wa),
        .wr_data(t_wd), .wr_n(t_wn), .cmd_valid(t_cv), .cmd_ready(t_cr), .cmd_op(P[9][1] ? 4'd3 : 4'd1), .cmd_wbase(16'd0), .cmd_rows(t_rows),
        .cmd_groups(8'(G)), .busy(t_busy), .done(t_done), .err_code(t_err), .perf_cycles(t_perf), .rd_addr(t_ra),
        .rd_data(t_rd), .tst_i(tst_i), .tst_o(tst_o));

    // ---------------------------------------------------------------- activation quantiser state
    logic [31:0] XB [0:63];
    logic [6:0]  ak;                 // element counter
    logic [7:0]  ag;                 // group
    logic        av;                 // read data valid
    logic [31:0] mx, inv, sxv;
    logic signed [31:0] isum;
    // quantiser arithmetic (combinational)
    // one function call per continuous assignment: Verilator 5.020 mis-simulated nested / repeated calls of the same
    // automatic function inside one clocked block (Icarus did not); this form is equivalent on both simulators.
    logic [31:0] c_sx, c_inv, c_xm, c_isf, c_xs;
    logic signed [31:0] c_qv;
    assign c_sx  = fp_div(mx, 32'h42FE0000);                                   // s = mx / 127
    assign c_inv = fp_div(32'h3F800000, (mx[30:0] != 0) ? c_sx : 32'h3F800000);  // inv = 1 / s
    assign c_xm  = fp_mul(XB[ak[5:0]], inv);
    assign c_qv  = f2i_rne(c_xm);                                              // q = lrintf(x * inv)
    assign c_isf = i2f(isum);
    assign c_xs  = fp_mul(sxv, c_isf);                                         // xs = sx * (float) isum
    logic [7:0]  QB [0:63];

    // ---------------------------------------------------------------- weight fetch state
    logic [31:0] ar_addr, ar_left, r_left, outst;
    logic [31:0] wi;                 // stream element index (code word / meta entry)
    logic [31:0] rr, gg;             // row within the block, group
    logic [WDW-1:0] MBUF;
    logic [WDW-1:0] mb_sh;           // MBUF shifted to the next unwritten meta entry (MW > 1)
    assign mb_sh = MBUF >> (32 * mu);
    logic [4:0]  mu;                 // meta unpack index
    logic [WDW-1:0] CBUF;            // WDW = 512: code beat being written (one pair or two singles)
    logic        cbv, cu;
    logic        mbv;
    logic [31:0] tot;                // elements of this phase (codes: nb*G, meta: nb*G)
    logic [8:0]  blen;
    always_comb begin
        // burst length: <= 16 beats, <= beats left, never across a 4 KB boundary (128 beats of 32 B)
        logic [31:0] to4k;
        to4k = (32'd4096 - (ar_addr & 32'hFFF)) >> BS;
        // compare at full width BEFORE narrowing: 9'(ar_left) wrapped to 0 for ar_left = 512, 1024, ... (A5 OLMoE run:
        // arlen = 255, a burst across 4 KB and a hang; found by tools/vz_a5_olmoe.py, regression in tests/test_rtl_a5.py)
        blen = (ar_left > 32'd16) ? 9'd16 : 9'(ar_left);
        if (32'(blen) > to4k) blen = 9'(to4k);
    end
    // MW = 8: entries written this cycle = min(entries left in the beat, entries left in the row)
    logic [31:0] m_bl, m_seg;
    always_comb begin
        m_bl  = (32'(EPB) - 32'(mu) < tot - wi) ? 32'(EPB) - 32'(mu) : tot - wi;
        if (m_bl > 32'd8) m_bl = 32'd8;                           // a tile meta write holds <= 8 entries
        m_seg = (m_bl < G - gg) ? m_bl : G - gg;
    end
    logic issue_ok;
    assign issue_ok = (st == S_WC || st == S_WM) && ar_left != 0 && outst < 32'(OUTS);
    // c_drain / m_drain: the code / meta beat buffer is emptied by this cycle's tile write. With BYP (every
    // configuration but the original MW = 1, WDW = 256 one, which keeps its cycle counts) the next beat is accepted in
    // that same cycle (the capture below is ordered after the drain), so the buffer never costs a bubble per beat.
    localparam bit BYP = (MW > 1) || (WDW > 256);
    logic c_pair, c_drain, m_drain;
    assign c_pair  = cbv && !cu && wi + 32'd2 <= tot && gg + 32'd2 <= G;
    assign c_drain = cbv && (c_pair || cu || wi + 32'd1 == tot);
    assign m_drain = mbv && (MW == 1 ? (32'(mu) == 32'(EPB - 1) || wi + 32'd1 == tot)
                                     : (32'(mu) + m_seg == 32'(EPB) || wi + m_seg == tot));
    assign m_rready = (st == S_WC && (CPB == 1 || !cbv || (BYP && c_drain))) ||
                      (st == S_WM && (!mbv || (BYP && m_drain)));

    // tile write address of stream element (rr, gg): lane = rr % LANES, word = (rr / LANES) * G + gg
    logic [15:0] twa;
    assign twa = 16'((32'(rr[LB-1:0]) << BANK_AW) | ((rr >> LB) * G + gg));

    // ---------------------------------------------------------------- memory port
    always_comb begin
        mem_we = 1'b0; mem_wa = '0; mem_wd = '0; mem_ra = '0;
        case (st)
            S_DESC: mem_ra = desc + 32'(ri);
            S_IDX:  mem_ra = P[6];
            S_ARD:  mem_ra = P[4] + 32'(ag) * 32'd64 + 32'(ak);
            default: ;
        endcase
        if (st == S_RES && rv) begin mem_we = 1'b1; mem_wa = P[5] + r0 + 32'(ri_res_q); mem_wd = t_rd; end
    end
    logic [31:0] ri_res, ri_res_q;
    assign t_ra = 16'((32'(ri_res[LB-1:0]) << OUT_AW) | (ri_res >> LB));

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_I; done <= 1'b0; err <= '0; ri <= '0; rv <= 1'b0; cb <= '0; mb <= '0; M <= '0; G <= '0; r0 <= '0;
            nb <= '0; id <= '0; ak <= '0; ag <= '0; av <= 1'b0; mx <= '0; inv <= '0; sxv <= '0; isum <= '0;
            ar_addr <= '0; ar_left <= '0; r_left <= '0; outst <= '0; wi <= '0; rr <= '0; gg <= '0; MBUF <= '0;
            mu <= '0; mbv <= 1'b0; tot <= '0; m_arvalid <= 1'b0; m_araddr <= '0; m_arlen <= '0;
            CBUF <= '0; cbv <= 1'b0; cu <= 1'b0; t_wn <= '0;
            t_wv <= 1'b0; t_sel <= 1'b0; t_meta <= 1'b0; t_wa <= '0; t_wd <= '0; t_cv <= 1'b0; t_rows <= '0;
            ri_res <= '0; ri_res_q <= '0; n_beats <= '0; max_outstanding <= '0; tile_cycles <= '0;
            for (int k = 0; k < 11; k++) P[k] <= '0;
        end else begin
            done <= 1'b0; t_wv <= 1'b0; t_cv <= 1'b0; t_wn <= '0;
`ifdef DBG
            if (t_wv) $display("TW sel=%0d meta=%0d addr=%h data=%h", t_sel, t_meta, t_wa, t_wd[255:0]);
`endif
            case (st)
                S_I: if (start) begin ri <= '0; rv <= 1'b0; err <= '0; st <= S_DESC; end
                S_DESC: begin
                    rv <= (ri < 4'd11);
                    if (rv) P[ri - 4'd1] <= mem_rd;
                    if (ri < 4'd11) ri <= ri + 4'd1;
                    else if (!rv) st <= S_CHK;
                end
                S_CHK: begin
                    G <= P[3] >> 6; M <= P[2]; cb <= P[0]; mb <= P[1];
                    if (P[2] == 0 || P[3] == 0 || P[3][5:0] != 0 || (P[3] >> 6) > 32'(1 << ACT_AW) || P[10] == 0 ||
                        P[10][LB-1:0] != 0 || (P[10] >> LB) * (P[3] >> 6) > 32'(1 << BANK_AW) ||
                        (P[10] >> LB) > 32'(1 << OUT_AW) || (P[9][1] && MXF == 0)) begin
                        err <= 4'd1; st <= S_DONE;
                    end else if (P[0][BS-1:0] != 0 || P[1][BS-1:0] != 0 ||
                                 // with an expert index the strides must be beat aligned too, else the address after
                                 // codes += idx * cstride is not (found by the formal proof, rtl/formal/fv_qmv.ys)
                                 (P[6] != 32'hFFFFFFFF && (P[7][BS-1:0] != 0 || P[8][BS-1:0] != 0))) begin
                        err <= 4'd2; st <= S_DONE;
                    end else st <= (P[6] != 32'hFFFFFFFF) ? S_IDX : ((P[9][0]) ? S_WC : S_ARD);
                    ak <= '0; ag <= '0; av <= 1'b0; r0 <= '0; mx <= '0;
                    nb <= (P[2] < P[10]) ? P[2] : P[10];
                end
                S_IDX: st <= S_IDX2;
                S_IDX2: begin
                    cb <= cb + mem_rd * P[7]; mb <= mb + mem_rd * P[8]; id <= mem_rd;
                    st <= P[9][0] ? S_WC : S_ARD;
                end
                // ------------------------------------------------ activation quantiser: read one group
                S_ARD: begin
                    av <= (ak < 7'd64);
                    if (av) begin
                        XB[6'(ak - 7'd1)] <= mem_rd;
                        if ({1'b0, mem_rd[30:0]} > {1'b0, mx[30:0]}) mx <= {1'b0, mem_rd[30:0]};
                    end
                    if (ak < 7'd64) ak <= ak + 7'd1;
                    else if (!av) begin
                        if (DIVW == 0) begin
                            // s = mx / 127 ; inv = 1 / s   (s = 1 when mx = 0)
                            sxv <= (mx[30:0] != 0) ? c_sx : 32'h0;
                            inv <= c_inv;
                            ak <= '0; isum <= '0; st <= S_AQ;
                        end else begin
                            dc <= 8'(DIVW - 1); st <= S_DIV;
                        end
                    end
                end
                S_DIV: begin                 // DIVW > 0 only: mx is stable here, the dividers settle
                    if (dc == 8'd0) begin
                        sxv <= (mx[30:0] != 0) ? c_sx : 32'h0;
                        inv <= c_inv;
                        ak <= '0; isum <= '0; st <= S_AQ;
                    end else dc <= dc - 8'd1;
                end
                S_AQ: begin                  // one element per cycle: q = lrintf(x * inv)
                    QB[ak[5:0]] <= c_qv[7:0];
                    isum <= isum + c_qv;
                    if (ak == 7'd63) st <= S_AW;
                    else ak <= ak + 7'd1;
                end
                S_AW: begin                  // two tile writes: the 64 int8, then sx / xs
                    if (ak == 7'd63) begin
                        t_wv <= 1'b1; t_sel <= 1'b1; t_meta <= 1'b0; t_wa <= 16'(ag);
                        for (int k = 0; k < 64; k++) t_wd[8*k +: 8] <= QB[k];
                        ak <= 7'd64;
                    end else begin
                        t_wv <= 1'b1; t_sel <= 1'b1; t_meta <= 1'b1; t_wa <= 16'(ag);
                        t_wd <= {448'b0, c_xs, sxv};
                        ak <= '0; av <= 1'b0; mx <= '0;
                        if (32'(ag) + 32'd1 == G) begin ag <= '0; st <= S_WC; end
                        else begin ag <= ag + 8'd1; st <= S_ARD; end
                    end
                end
                // ------------------------------------------------ weight codes
                S_WC, S_WM: begin
                    if (wi == 0 && ar_left == 0 && r_left == 0 && !m_arvalid && outst == 0 && !mbv && tot == 0) begin
                        // phase start
                        tot     <= nb * G;
                        if (st == S_WC) begin
                            ar_addr <= cb + r0 * G * 32'd32;
                            ar_left <= (nb * G + 32'(CPB - 1)) / 32'(CPB); r_left <= (nb * G + 32'(CPB - 1)) / 32'(CPB);
                        end else begin
                            ar_addr <= mb + r0 * G * 32'd4;
                            ar_left <= (nb * G + 32'(EPB - 1)) / 32'(EPB); r_left <= (nb * G + 32'(EPB - 1)) / 32'(EPB);
                        end
                        rr <= '0; gg <= '0;
                    end
                    // AR channel
                    if (m_arvalid && m_arready) begin
                        m_arvalid <= 1'b0;
                    end else if (!m_arvalid && issue_ok && tot != 0) begin
                        m_arvalid <= 1'b1; m_araddr <= ar_addr; m_arlen <= 8'(blen - 9'd1);
                        ar_addr <= ar_addr + 32'(blen) * 32'(BB); ar_left <= ar_left - 32'(blen);
                    end
                    begin
                        logic [31:0] o;
                        o = outst + 32'(!m_arvalid && issue_ok && tot != 0) - 32'(m_rvalid && m_rready && m_rlast);
                        outst <= o;
                        if (o > max_outstanding) max_outstanding <= o;
                    end
                    // WDW = 512 codes: a pair when both entries are left and in the same row, else one at a time
                    if (st == S_WC && CPB > 1 && cbv) begin
                        t_wv <= 1'b1; t_sel <= 1'b0; t_meta <= 1'b0; t_wa <= twa;
                        if (c_pair) begin
                            t_wd <= 512'(CBUF); t_wn <= 4'd2;
                            wi <= wi + 32'd2; cbv <= 1'b0;
                            if (gg + 32'd2 == G) begin gg <= '0; rr <= rr + 32'd1; end else gg <= gg + 32'd2;
                        end else begin
                            t_wd <= 512'(CBUF[256*cu +: 256]); t_wn <= 4'd1;
                            wi <= wi + 32'd1; cu <= 1'b1;
                            if (cu || wi + 32'd1 == tot) cbv <= 1'b0;
                            if (gg + 32'd1 == G) begin gg <= '0; rr <= rr + 32'd1; end else gg <= gg + 32'd1;
                        end
                    end
                    if (st == S_WM && mbv && MW == 1) begin
                        t_wv <= 1'b1; t_sel <= 1'b0; t_meta <= 1'b1; t_wa <= twa;
                        t_wd <= {480'b0, MBUF[32*mu +: 32]};
                        wi <= wi + 32'd1;
                        if (gg + 32'd1 == G) begin gg <= '0; rr <= rr + 32'd1; end else gg <= gg + 32'd1;
                        if (32'(mu) == 32'(EPB - 1) || wi + 32'd1 == tot) mbv <= 1'b0;
                        mu <= mu + 5'd1;
                    end else if (st == S_WM && mbv) begin
                        t_wv <= 1'b1; t_sel <= 1'b0; t_meta <= 1'b1; t_wa <= twa;
                        t_wd <= 512'(mb_sh); t_wn <= 4'(m_seg);
                        wi <= wi + m_seg;
                        if (gg + m_seg == G) begin gg <= '0; rr <= rr + 32'd1; end else gg <= gg + m_seg;
                        if (32'(mu) + m_seg == 32'(EPB) || wi + m_seg == tot) mbv <= 1'b0;
                        mu <= mu + 5'(m_seg);
                    end
                    // R channel (after the drains: a beat captured in a drain cycle refills the buffer)
                    if (m_rvalid && m_rready) begin
                        n_beats <= n_beats + 32'd1;
                        r_left  <= r_left - 32'd1;
                        if (m_rresp != 2'd0) err <= 4'd3;
                        if (st == S_WC && CPB == 1) begin
                            t_wv <= 1'b1; t_sel <= 1'b0; t_meta <= 1'b0; t_wa <= twa; t_wd <= 512'(m_rdata);
                            wi <= wi + 32'd1;
                            if (gg + 32'd1 == G) begin gg <= '0; rr <= rr + 32'd1; end else gg <= gg + 32'd1;
                        end else if (st == S_WC) begin
                            CBUF <= m_rdata; cbv <= 1'b1; cu <= 1'b0;
                        end else begin
                            MBUF <= m_rdata; mbv <= 1'b1; mu <= '0;
                        end
                    end
                    // phase end
                    if (tot != 0 && wi == tot && r_left == 0 && !mbv && !cbv) begin
                        wi <= '0; tot <= '0; outst <= '0;
                        if (err != 4'd0) st <= S_DONE;
                        else st <= (st == S_WC) ? S_WM : S_QMV;
                    end
                end
                // ------------------------------------------------ tile QMV and results
                S_QMV: begin
                    t_rows <= 16'(nb); t_cv <= 1'b1;
                    if (t_cv && t_cr) begin t_cv <= 1'b0; st <= S_QWT; end
                end
                S_QWT: if (t_done) begin
                    tile_cycles <= tile_cycles + t_perf;
                    if (t_err != 4'd0) begin err <= 4'd4; st <= S_DONE; end
                    else begin ri_res <= '0; rv <= 1'b0; st <= S_RES; end
                end
                S_RES: begin                 // tile read latency 1
                    rv <= (ri_res < nb); ri_res_q <= ri_res;
                    if (ri_res < nb) ri_res <= ri_res + 32'd1;
                    else if (!rv) begin
                        r0 <= r0 + nb;
                        if (r0 + nb >= M) st <= S_DONE;
                        else begin
                            nb <= (M - r0 - nb < P[10]) ? (M - r0 - nb) : P[10];
                            st <= S_WC;
                        end
                    end
                end
                S_DONE: begin done <= 1'b1; st <= S_I; end
                default: st <= S_I;
            endcase
        end
    end
`ifdef FORMAL
    // Q3 formal (rtl/formal/fv_qmv.ys): control, AXI master and memory-port properties of the QMV unit for ANY tile
    // behaviour (the vz_tile instance is deleted; its outputs are free every cycle) and ANY data in the data memory
    // (descriptor words, expert index). The AXI slave is modelled by its obligations only: an R beat only for an
    // accepted burst, in order, RLAST exactly on a burst's last beat (formal-only queue below); ARREADY / RVALID /
    // RRESP / RDATA are otherwise free.
    localparam int FQ = (OUTS > 1) ? $clog2(OUTS) : 1;
    logic [8:0]  fq [0:OUTS-1];                   // beats of the accepted bursts, in order
    logic [FQ:0] fqn;                             // accepted bursts not yet complete
    logic [FQ-1:0] fqh;                           // head
    logic [8:0]  fhb;                             // beats of the head burst already received
    logic        f_past, f_arv, f_arr, f_rerr;
    logic [31:0] f_ara;
    logic [7:0]  f_arl;
    logic [31:0] f_infl;                          // beats of accepted bursts not yet received
    initial f_past = 1'b0;
    always_comb begin
        f_infl = 32'd0;
        for (int k = 0; k < OUTS; k++)
            if (32'(k) < 32'(fqn)) f_infl = f_infl + 32'(fq[FQ'(32'(fqh) + 32'(k))]);
        f_infl = f_infl - 32'(fhb);
    end
    always_ff @(posedge clk) begin
        f_past <= 1'b1; f_arv <= m_arvalid; f_arr <= m_arready; f_ara <= m_araddr; f_arl <= m_arlen;
        if (!rst_n) begin fqn <= '0; fqh <= '0; fhb <= '0; f_rerr <= 1'b0; end
        else begin
            if (st == S_I && start) f_rerr <= 1'b0;
            if (m_rvalid && m_rready && m_rresp != 2'd0) f_rerr <= 1'b1;
            if (m_arvalid && m_arready) fq[FQ'(32'(fqh) + 32'(fqn))] <= 9'(m_arlen) + 9'd1;
            if (m_rvalid && m_rready) begin
                if (m_rlast) begin fhb <= '0; fqh <= fqh + 1'b1; end
                else fhb <= fhb + 9'd1;
            end
            fqn <= fqn + (FQ+1)'(m_arvalid && m_arready) - (FQ+1)'(m_rvalid && m_rready && m_rlast);
        end
    end
    always_comb begin
        // slave obligations
        assume (!m_rvalid || fqn != '0);
        if (m_rvalid && fqn != '0) assume (m_rlast == (fhb + 9'd1 == fq[fqh]));
        // ---- properties
        if (f_past && rst_n) begin
            // AR handshake: address / length held until accepted
            if (f_arv && !f_arr) assert (m_arvalid && m_araddr == f_ara && m_arlen == f_arl);
        end
        if (m_arvalid) begin
            assert (st == S_WC || st == S_WM);                         // weight reads only in the weight phases
            assert (m_arlen <= 8'd15);                                 // <= 16 beats
            assert (m_araddr[BS-1:0] == '0);                           // beat aligned
            assert (32'(m_araddr[11:0]) + (32'(m_arlen) + 32'd1) * 32'(BB) <= 32'd4096);   // never across 4 KB
        end
        if (m_rready) assert (st == S_WC || st == S_WM);
        assert (32'(fqn) + 32'(m_arvalid) <= 32'(OUTS));                // at most OUTS bursts in flight
        // no burst abandoned: every phase ends with nothing requested and nothing in flight
        if (st != S_WC && st != S_WM) assert (fqn == '0 && !m_arvalid && r_left == 0 && ar_left == 0);
        // data memory: writes only while storing results, only inside y[0 .. M)
        if (mem_we) assert (st == S_RES && rv && r0 + ri_res_q < M && mem_wa == P[5] + r0 + ri_res_q);
        // an AXI error response is never dropped: the unit ends with err 3 and never computes / stores with it
        if (f_rerr && st != S_I) assert (err == 4'd3 && st != S_QMV && st != S_QWT && st != S_RES);
        if (done) assert (st == S_I);
        // ---- helper invariants (inductive strengthening)
        assert (32'(fqn) <= 32'(OUTS) && outst == 32'(fqn) + 32'(m_arvalid));
        if (fqn == '0) assert (fhb == '0);
        for (int k = 0; k < OUTS; k++)
            if (32'(k) < 32'(fqn)) assert (fq[FQ'(32'(fqh) + 32'(k))] != 9'd0 && fq[FQ'(32'(fqh) + 32'(k))] <= 9'd16);
        if (fqn != '0) assert (fhb < fq[fqh]);
        if (st == S_WC || st == S_WM)
            assert (64'(r_left) == 64'(ar_left) + (m_arvalid ? 64'(m_arlen) + 64'd1 : 64'd0) + 64'(f_infl));
        if (m_arvalid) assert (32'(m_arlen) + 32'd1 <= 32'd16);
        if (st != S_I && st != S_DESC && st != S_CHK && st != S_DONE) assert (cb[BS-1:0] == '0 && mb[BS-1:0] == '0);
        if (st == S_IDX || st == S_IDX2) assert (P[7][BS-1:0] == '0 && P[8][BS-1:0] == '0);
        if ((st == S_WC || st == S_WM) && tot != 0) assert (ar_addr[BS-1:0] == '0);
        if (st == S_WC || st == S_WM || st == S_QMV || st == S_QWT || st == S_RES || st == S_ARD || st == S_AQ ||
            st == S_AW || st == S_IDX || st == S_IDX2 || st == S_DIV) begin
            assert (P[10] != 0 && P[10][LB-1:0] == '0 && M != 0 && nb != 0 && r0 + nb <= M && r0 < M);
            assert (r0 + nb >= r0);                                      // no wrap
            assert (r0[LB-1:0] == '0 && (nb == P[10] || r0 + nb == M));
        end
        if (st != S_WC && st != S_WM) assert (tot == 0 && wi == 0 && !mbv && !cbv);
        if ((st == S_WC || st == S_WM) && tot == 0) assert (wi == 0 && !mbv && !cbv && r_left == 0 && ar_left == 0 &&
                                                            !m_arvalid && fqn == '0);
        if (st == S_RES && rv) assert (ri_res_q < nb);
        if (st == S_RES) assert (ri_res <= nb);
        if (f_rerr && (st == S_WC || st == S_WM)) assert (err == 4'd3);
        if (f_rerr) assert (st != S_ARD && st != S_AQ && st != S_AW && st != S_IDX && st != S_IDX2 && st != S_CHK && st != S_DESC &&
                            st != S_DIV);
        if (DIVW == 0) assert (st != S_DIV);                             // DIVW (VZP-1): the wait state only when enabled
        if (st == S_DIV) assert (32'(dc) < 32'(DIVW) && !av && ak == 7'd64);
        // MXFP4 (flags bit 1) reaches the tile only in an MXF build: a default build rejects it at S_CHK (error 1)
        if (MXF == 0 && st != S_I && st != S_DESC && st != S_CHK && st != S_DONE) assert (!P[9][1]);
        if (t_cv) assert (MXF != 0 || !P[9][1]);
    end
`endif
endmodule
/* verilator lint_on UNUSEDSIGNAL */
