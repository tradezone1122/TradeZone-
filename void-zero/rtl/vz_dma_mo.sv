// VOID ZERO RTL — A-item: DMA engine with MULTIPLE OUTSTANDING READ bursts (variant of rtl/vz_dma.sv, same ports plus
// parameter OUTS). rtl/vz_dma.sv (one burst outstanding, formally checked in H9) is kept unchanged.
// Reads: up to OUTS AR bursts are in flight; R beats (in order, AXI) are written to the local memory one per cycle
// (RREADY = 1). A burst's words count in `moved` when its last beat arrives with OKAY. On the first SLVERR / DECERR no new
// burst is issued, the outstanding bursts are drained (AXI requires it), then done with err 3 / 4. Local-memory effect
// identical to rtl/vz_dma.sv: every beat up to the end of the first failing burst is written (data returned with the
// error response, as vz_dma does), beats of later bursts already in flight are NOT written. `moved` is identical;
// `n_bursts` (issued bursts) can be larger by up to OUTS-1 on an error, because bursts were already in flight. Writes: as rtl/vz_dma.sv (one burst outstanding). Burst rules as rtl/vz_dma.sv (INCR, size 4, <= MAXB beats,
// no 4 KB crossing). Errors 1, 2, 5, 6 as rtl/vz_dma.sv. Model / test: tests/test_rtl_dma_mo.py (HDL-SIM, cycles only).
module vz_dma_mo #(
    parameter int OUTS = 4,
    parameter int MAXB = 16,
    parameter int LAW  = 12               // local memory words = 2^LAW
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         start,
    input  logic         dir,
    input  logic [31:0]  ext,
    input  logic [15:0]  loc,
    input  logic [15:0]  len,
    output logic         busy,
    output logic         done,
    output logic [2:0]   err,
    output logic [15:0]  moved,
    output logic [31:0]  n_bursts,
    // local memory
    output logic         l_we,
    output logic [15:0]  l_wa,
    output logic [31:0]  l_wd,
    output logic [15:0]  l_ra,
    input  logic [31:0]  l_rd,           // registered read: valid the cycle after l_ra
    // AXI4 master
    output logic [31:0]  m_araddr,
    output logic [7:0]   m_arlen,
    output logic [2:0]   m_arsize,
    output logic [1:0]   m_arburst,
    output logic         m_arvalid,
    input  logic         m_arready,
    input  logic [31:0]  m_rdata,
    input  logic [1:0]   m_rresp,
    input  logic         m_rlast,
    input  logic         m_rvalid,
    output logic         m_rready,
    output logic [31:0]  m_awaddr,
    output logic [7:0]   m_awlen,
    output logic [2:0]   m_awsize,
    output logic [1:0]   m_awburst,
    output logic         m_awvalid,
    input  logic         m_awready,
    output logic [31:0]  m_wdata,
    output logic [3:0]   m_wstrb,
    output logic         m_wlast,
    output logic         m_wvalid,
    input  logic         m_wready,
    input  logic [1:0]   m_bresp,
    input  logic         m_bvalid,
    output logic         m_bready
);
    localparam logic [2:0] I = 3'd0, AR = 3'd1, AW = 3'd3, WR = 3'd4, WD = 3'd5, B = 3'd6;
    logic [2:0]  st;
    logic [31:0] ea;                     // next external byte address
    logic [15:0] la, left, beat, blen;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [1:0]  resp;                   // (unused here: per-beat error tracking below)
    /* verilator lint_on UNUSEDSIGNAL */
    localparam int OW = $clog2(OUTS + 1) + 1;
    logic [OW-1:0] outst;                // bursts accepted and not yet completed
    logic [15:0] bl_q [0:OUTS-1];        // lengths of the outstanding bursts (in order)
    logic [$clog2(OUTS)-1:0] wp_q, rp_q;
    logic [15:0] la_r;                   // local address of the next read beat
    logic        rerr, bad, stopw;
    logic [2:0]  rcode;
    assign busy = (st != I);
    assign m_arsize = 3'd2; assign m_arburst = 2'b01; assign m_awsize = 3'd2; assign m_awburst = 2'b01;
    assign m_wstrb = 4'hF;
    assign m_rready = (st == AR);
    assign m_bready = (st == B);

    // beats of the next burst: min(left, MAXB, words to the next 4 KB boundary)
    logic [15:0] to4k, nb;
    always_comb begin
        to4k = 16'((32'h1000 - {20'b0, ea[11:0]}) >> 2);
        nb = left;
        if (nb > 16'(MAXB)) nb = 16'(MAXB);
        if (nb > to4k) nb = to4k;
    end

    always_comb begin
        l_we = 1'b0; l_wa = la_r; l_wd = m_rdata;
        if (st == AR && m_rvalid && !stopw) l_we = 1'b1;
        l_ra = 16'(la + beat);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= I; done <= 1'b0; err <= '0; moved <= '0; n_bursts <= '0; ea <= '0; la <= '0; left <= '0;
            beat <= '0; blen <= '0; resp <= '0; outst <= '0; wp_q <= '0; rp_q <= '0; la_r <= '0; rerr <= 1'b0;
            bad <= 1'b0; rcode <= '0; stopw <= 1'b0;
            m_araddr <= '0; m_arlen <= '0; m_arvalid <= 1'b0; m_awaddr <= '0; m_awlen <= '0; m_awvalid <= 1'b0;
            m_wdata <= '0; m_wlast <= 1'b0; m_wvalid <= 1'b0;
        end else begin
            done <= 1'b0;
            case (st)
                I: if (start) begin
                    moved <= '0; err <= '0; n_bursts <= '0;
                    if (ext[1:0] != 2'b00)                                   begin err <= 3'd1; done <= 1'b1; end
                    else if (len == 16'd0)                                   begin err <= 3'd2; done <= 1'b1; end
                    else if (17'(loc) + 17'(len) > 17'(1 << LAW))            begin err <= 3'd5; done <= 1'b1; end
                    else if (33'(ext) + 33'({len, 2'b00}) > 33'h1_0000_0000) begin err <= 3'd6; done <= 1'b1; end
                    else begin
                        ea <= ext; la <= loc; left <= len; la_r <= loc; rerr <= 1'b0; bad <= 1'b0; stopw <= 1'b0;
                        outst <= '0; wp_q <= '0; rp_q <= '0;
                        st <= dir ? AW : AR;
                    end
                end
                AR: begin                                   // issue + receive (multiple outstanding)
                    if (m_arvalid && m_arready) begin
                        m_arvalid <= 1'b0; n_bursts <= n_bursts + 32'd1;
                        ea <= ea + {14'b0, blen, 2'b00}; left <= left - blen;
                        bl_q[wp_q] <= blen; wp_q <= wp_q + 1'b1;
                    end else if (!m_arvalid && left != 16'd0 && !rerr && !(m_rvalid && m_rresp[1]) && 32'(outst) < 32'(OUTS)) begin
                        m_araddr <= ea; m_arlen <= 8'(nb - 16'd1); m_arvalid <= 1'b1; blen <= nb;
                    end
                    outst <= outst + OW'(m_arvalid && m_arready) - OW'(m_rvalid && m_rlast);
                    if (m_rvalid) begin
                        if (!stopw) la_r <= la_r + 16'd1;
                        if (m_rresp[1] && !rerr) begin rerr <= 1'b1; rcode <= (m_rresp == 2'b11) ? 3'd4 : 3'd3; end
                        if (m_rlast) begin
                            rp_q <= rp_q + 1'b1;
                            if (!rerr && !m_rresp[1] && !bad) moved <= moved + bl_q[rp_q];
                            bad <= 1'b0;
                            if (rerr || m_rresp[1] || bad) stopw <= 1'b1;   // first failing burst ends here
                        end else if (m_rresp[1]) bad <= 1'b1;
                    end
                    // finished: everything issued and nothing outstanding (or an error and the bursts drained)
                    if (!m_arvalid && (left == 16'd0 || rerr) &&
                        outst + OW'(m_arvalid && m_arready) - OW'(m_rvalid && m_rlast) == '0 && !(m_arvalid && m_arready)) begin
                        done <= 1'b1; st <= I;
                        if (rerr || (m_rvalid && m_rresp[1])) err <= rerr ? rcode : ((m_rresp == 2'b11) ? 3'd4 : 3'd3);
                    end
                end
                AW: if (!m_awvalid) begin
                    m_awaddr <= ea; m_awlen <= 8'(nb - 16'd1); m_awvalid <= 1'b1; blen <= nb; beat <= '0;
                end else if (m_awready) begin
                    m_awvalid <= 1'b0; n_bursts <= n_bursts + 32'd1; st <= WR;
                end
                WR: st <= WD;                                     // local read of beat `beat` issued (l_ra)
                WD: if (!m_wvalid) begin
                    m_wdata <= l_rd; m_wvalid <= 1'b1; m_wlast <= (beat + 16'd1 == blen);
                end else if (m_wready) begin
                    m_wvalid <= 1'b0; m_wlast <= 1'b0; beat <= beat + 16'd1;
                    st <= (beat + 16'd1 == blen) ? B : WR;
                end
                B: if (m_bvalid) begin
                    if (m_bresp[1]) begin err <= (m_bresp == 2'b11) ? 3'd4 : 3'd3; done <= 1'b1; st <= I; end
                    else begin
                        moved <= moved + blen;
                        ea <= ea + {14'b0, blen, 2'b00}; la <= la + blen; left <= left - blen;
                        if (left == blen) begin done <= 1'b1; st <= I; end
                        else st <= AW;
                    end
                end
                default: st <= I;
            endcase
        end
    end
`ifdef FORMAL
    // A-item formal (rtl/formal/fv_dma_mo.ys): AXI master properties as rtl/vz_dma.sv H9, plus the outstanding-burst
    // bound, for any slave that only returns R beats for accepted bursts (assumption below; AXI requires it).
    logic        f_past, f_arv, f_arr, f_awv, f_awr, f_wv, f_wr, f_wl;
    logic [31:0] f_ara, f_awa, f_wd;
    logic [7:0]  f_arl, f_awl;
    initial f_past = 1'b0;
    always_ff @(posedge clk) begin
        f_past <= 1'b1;
        f_arv <= m_arvalid; f_arr <= m_arready; f_ara <= m_araddr; f_arl <= m_arlen;
        f_awv <= m_awvalid; f_awr <= m_awready; f_awa <= m_awaddr; f_awl <= m_awlen;
        f_wv <= m_wvalid; f_wr <= m_wready; f_wd <= m_wdata; f_wl <= m_wlast;
    end
    always_comb begin
        assume (!m_rvalid || (st == AR && outst != '0));                // slave: R only for an accepted burst
        if (f_past && rst_n) begin
            if (f_arv && !f_arr) assert (m_arvalid && m_araddr == f_ara && m_arlen == f_arl);
            if (f_awv && !f_awr) assert (m_awvalid && m_awaddr == f_awa && m_awlen == f_awl);
            if (f_wv && !f_wr)   assert (m_wvalid && m_wdata == f_wd && m_wlast == f_wl);
            if (m_arvalid && !f_arv) assert (!rerr && 32'(outst) < OUTS);   // no new burst after an error / when full
        end
        if (m_arvalid) begin
            assert (32'(m_arlen) < MAXB);
            assert (32'(m_araddr[11:0]) + (32'(m_arlen) + 1) * 4 <= 32'h1000);
            assert (m_araddr[1:0] == 2'b00);
            assert (st == AR && 16'(m_arlen) + 16'd1 == blen && blen <= left);
        end
        if (m_awvalid) begin
            assert (32'(m_awlen) < MAXB);
            assert (32'(m_awaddr[11:0]) + (32'(m_awlen) + 1) * 4 <= 32'h1000);
            assert (st == AW && m_awaddr == ea && 16'(m_awlen) + 16'd1 == blen && blen <= left);
        end
        if (m_wvalid) assert (st == WD && beat < blen && m_wlast == (beat + 16'd1 == blen));
        assert (32'(outst) <= OUTS);                                    // at most OUTS bursts in flight
        if (st != AR) assert (outst == '0);
        if (l_we) assert (st == AR && !stopw);                          // local writes only while reading, never after
        if (st != I) assert (ea[1:0] == 2'b00);
        if (st == AW) assert (nb != 16'd0 && left != 16'd0);
        if (st == WR || st == WD || st == B) assert (blen != 16'd0 && blen <= left && 32'(blen) <= MAXB);
        if (st == WR || st == WD) assert (beat < blen);
        if (st == B) assert (beat == blen);
        // helper invariants: in-order queue of outstanding burst lengths
        assert (2'(wp_q - rp_q) == 2'(outst) && (outst != 3'd4 || wp_q == rp_q));
        if (m_arvalid) assert (blen != 16'd0 && 32'(blen) <= MAXB && m_araddr == ea);
        if (m_arvalid) assert (32'(outst) < OUTS);
        if (stopw || bad) assert (rerr);
        if (st == AR && left != 16'd0) assert (nb != 16'd0);
        assert (!(m_arvalid && m_awvalid));
        assert (st <= B && st != 3'd2);
    end
`endif
endmodule
