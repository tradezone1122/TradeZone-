// VOID ZERO RTL — A4 (general DMA): WIDE DMA engine, AXI data width DW = 256 (or 64 / 128 / 512) bits, i.e.
// WN = DW / 32 words per beat. Variant of rtl/vz_dma_mo.sv (kept unchanged and still the default of vz_engine2);
// same command, same error codes, same `moved` meaning (words), same local-memory effect.
//
// Transfers: `len` words between external byte address `ext` (4-byte aligned, as before) and local word address
// `loc`. The AXI side works in whole beats: bursts start at ext rounded down to the beat (NB = DW / 8 bytes),
// ARSIZE / AWSIZE = log2(NB), INCR, <= MAXB beats, never crossing a 4 KB boundary. The first beat may start inside a
// beat (word offset o = ext[log2(NB)-1:2]); the last beat may end inside one.
//   Read  (dir 0): up to OUTS bursts outstanding; each R beat writes its useful words (first beat: words o..; last
//                  beat: up to the end) to the local memory IN ONE CYCLE through a WN-word write port (l_wcnt words
//                  from l_wa; word i = l_wd[32i +: 32]). RREADY = 1.
//   Write (dir 1): local words are read WN at a time (l_rd: WN words from l_ra, registered) and sent with byte strobes
//                  covering exactly the `len` words (bytes outside are strobed off). One burst outstanding.
// Errors (as rtl/vz_dma.sv / vz_dma_mo.sv): 1 ext not 4-byte aligned, 2 len 0, 3 SLVERR, 4 DECERR, 5 local range
// beyond 2^LAW, 6 ext range beyond 4 GB. On a read error: no new burst, outstanding bursts drained, beats up to the end
// of the first failing burst are written, later beats are not (as vz_dma_mo). A beat is read whole, so an AXI slave
// may return DECERR for a beat whose requested words lie inside its range but whose other words do not (images are
// padded to a beat multiple; tools/vz_a5.py seq2_exec models this with DDW).
// Model / tests: tests/test_rtl_dma_w.py (unit, against a Python model, AXI latency / backpressure), tests via
// vz_engine2 DDW = 256 (bit-exact vs tools/vz_a5.py seq2_exec). Formal: rtl/formal/fv_dma_w.ys.
module vz_dma_w #(
    parameter int OUTS = 8,
    parameter int MAXB = 16,
    parameter int LAW  = 16,              // local memory words = 2^LAW
    parameter int DW   = 256
) (
    input  logic            clk,
    input  logic            rst_n,
    input  logic            start,
    input  logic            dir,
    input  logic [31:0]     ext,
    input  logic [15:0]     loc,
    input  logic [15:0]     len,
    output logic            busy,
    output logic            done,
    output logic [2:0]      err,
    output logic [15:0]     moved,
    output logic [31:0]     n_bursts,
    // local memory (WN-word ports)
    output logic            l_we,
    output logic [15:0]     l_wa,
    output logic [4:0]      l_wcnt,       // words written this cycle (1..WN), from l_wa
    output logic [DW-1:0]   l_wd,
    output logic [15:0]     l_ra,
    input  logic [DW-1:0]   l_rd,         // WN words from l_ra, valid the cycle after
    // AXI4 master
    output logic [31:0]     m_araddr,
    output logic [7:0]      m_arlen,
    output logic [2:0]      m_arsize,
    output logic [1:0]      m_arburst,
    output logic            m_arvalid,
    input  logic            m_arready,
    input  logic [DW-1:0]   m_rdata,
    input  logic [1:0]      m_rresp,
    input  logic            m_rlast,
    input  logic            m_rvalid,
    output logic            m_rready,
    output logic [31:0]     m_awaddr,
    output logic [7:0]      m_awlen,
    output logic [2:0]      m_awsize,
    output logic [1:0]      m_awburst,
    output logic            m_awvalid,
    input  logic            m_awready,
    output logic [DW-1:0]   m_wdata,
    output logic [DW/8-1:0] m_wstrb,
    output logic            m_wlast,
    output logic            m_wvalid,
    input  logic            m_wready,
    input  logic [1:0]      m_bresp,
    input  logic            m_bvalid,
    output logic            m_bready
);
    localparam int NB = DW / 8;             // bytes per beat
    localparam int WN = DW / 32;            // words per beat
    localparam int BB = $clog2(NB);         // byte-offset bits of a beat
    localparam int OB = $clog2(WN);         // word-offset bits of a beat
    localparam logic [2:0] I = 3'd0, AR = 3'd1, AW = 3'd3, WR = 3'd4, WD = 3'd5, B = 3'd6;
    localparam int OW = $clog2(OUTS + 1) + 1;
    localparam int QW = (OUTS > 1) ? $clog2(OUTS) : 1;

    logic [2:0]  st;
    logic [31:0] ea;                        // next beat-aligned external byte address (AR / AW)
    logic [16:0] lb;                        // beats left to issue
    logic [15:0] blen;                      // beats of the burst being issued / written
    logic [OB-1:0] o0;                      // word offset of the first word in its beat
    logic [16:0] rw;                        // read: words left to write locally; write: words left to send
    logic        first;                     // next R beat / W beat is the transfer's first
    logic [15:0] la_r;                      // local address of the next word (read: next write; write: next read)
    logic [OW-1:0] outst;
    logic [QW-1:0] wp_q, rp_q;
    logic [15:0] bw;                        // words written by the current R burst (counted into `moved` on rlast OK)
    logic        rerr, bad, stopw;
    logic [2:0]  rcode;
    logic [15:0] beat;                      // write: beat within the burst
    logic [16:0] wburst;                    // write: words of the current burst (moved on OKAY)
    logic [4:0]  wc;                        // write: words of the beat being sent
    assign busy = (st != I);
    assign m_arsize = 3'(BB); assign m_arburst = 2'b01; assign m_awsize = 3'(BB); assign m_awburst = 2'b01;
    assign m_rready = (st == AR);
    assign m_bready = (st == B);

    // beats of the next burst: min(beats left, MAXB, beats to the next 4 KB boundary)
    logic [16:0] to4k, nb;
    always_comb begin
        to4k = 17'((32'h1000 - {20'b0, ea[11:0]}) >> BB);
        nb = lb;
        if (nb > 17'(MAXB)) nb = 17'(MAXB);
        if (nb > to4k) nb = to4k;
    end

    // words in the current beat: first beat starts at o0; never more than what is left
    logic [4:0]  cw;                        // useful words of the beat at the head (R receive or W send)
    logic [OB-1:0] sh;                      // word shift of that beat (o0 for the first beat, else 0)
    always_comb begin
        sh = first ? o0 : '0;
        cw = 5'(WN) - 5'(sh);
        if (17'(cw) > rw) cw = 5'(rw);
    end

    // write strobes of the beat being sent: words sh .. sh + wc - 1
    logic [DW/8-1:0] wsb;
    always_comb for (int k = 0; k < WN; k++)
        wsb[4*k +: 4] = (32'(k) >= 32'(sh) && 32'(k) < 32'(sh) + 32'(wc)) ? 4'hF : 4'h0;

    // ---------------------------------------------------------------- local memory side
    always_comb begin
        l_we = 1'b0; l_wa = la_r; l_wcnt = cw; l_wd = m_rdata >> (32 * sh);
        if (st == AR && m_rvalid && !stopw && rw != 17'd0) l_we = 1'b1;
        l_ra = la_r;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= I; done <= 1'b0; err <= '0; moved <= '0; n_bursts <= '0; ea <= '0; lb <= '0; blen <= '0; o0 <= '0;
            rw <= '0; first <= 1'b0; la_r <= '0; outst <= '0; wp_q <= '0; rp_q <= '0; bw <= '0; rerr <= 1'b0;
            bad <= 1'b0; stopw <= 1'b0; rcode <= '0; beat <= '0; wburst <= '0; wc <= '0;
            m_araddr <= '0; m_arlen <= '0; m_arvalid <= 1'b0; m_awaddr <= '0; m_awlen <= '0; m_awvalid <= 1'b0;
            m_wdata <= '0; m_wstrb <= '0; m_wlast <= 1'b0; m_wvalid <= 1'b0;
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
                        ea <= {ext[31:BB], BB'(0)};
                        o0 <= ext[BB-1:2];
                        lb <= 17'((32'(ext[BB-1:2]) + 32'(len) + 32'(WN - 1)) >> OB);
                        rw <= 17'(len); first <= 1'b1; la_r <= loc;
                        rerr <= 1'b0; bad <= 1'b0; stopw <= 1'b0; bw <= '0;
                        outst <= '0; wp_q <= '0; rp_q <= '0;
                        st <= dir ? AW : AR;
                    end
                end
                AR: begin                                   // issue + receive (multiple outstanding)
                    if (m_arvalid && m_arready) begin
                        m_arvalid <= 1'b0; n_bursts <= n_bursts + 32'd1;
                        ea <= ea + 32'(blen) * 32'(NB); lb <= lb - 17'(blen);
                        wp_q <= wp_q + 1'b1;
                    end else if (!m_arvalid && lb != 17'd0 && !rerr && !(m_rvalid && m_rresp[1]) && 32'(outst) < 32'(OUTS)) begin
                        m_araddr <= ea; m_arlen <= 8'(nb - 17'd1); m_arvalid <= 1'b1; blen <= 16'(nb);
                    end
                    outst <= outst + OW'(m_arvalid && m_arready) - OW'(m_rvalid && m_rlast);
                    if (m_rvalid) begin
                        if (!stopw && rw != 17'd0) begin
                            la_r <= la_r + 16'(cw); rw <= rw - 17'(cw); first <= 1'b0;
                        end
                        if (m_rresp[1] && !rerr) begin rerr <= 1'b1; rcode <= (m_rresp == 2'b11) ? 3'd4 : 3'd3; end
                        if (m_rlast) begin
                            rp_q <= rp_q + 1'b1;
                            if (!rerr && !m_rresp[1] && !bad) moved <= moved + bw + ((!stopw && rw != 17'd0) ? 16'(cw) : 16'd0);
                            bw <= '0; bad <= 1'b0;
                            if (rerr || m_rresp[1] || bad) stopw <= 1'b1;   // first failing burst ends here
                        end else begin
                            if (!stopw && rw != 17'd0) bw <= bw + 16'(cw);
                            if (m_rresp[1]) bad <= 1'b1;
                        end
                    end
                    if (!m_arvalid && (lb == 17'd0 || rerr) &&
                        outst + OW'(m_arvalid && m_arready) - OW'(m_rvalid && m_rlast) == '0 && !(m_arvalid && m_arready)) begin
                        done <= 1'b1; st <= I;
                        if (rerr || (m_rvalid && m_rresp[1])) err <= rerr ? rcode : ((m_rresp == 2'b11) ? 3'd4 : 3'd3);
                    end
                end
                AW: if (!m_awvalid) begin
                    m_awaddr <= ea; m_awlen <= 8'(nb - 17'd1); m_awvalid <= 1'b1; blen <= 16'(nb); beat <= '0;
                    wburst <= '0;
                end else if (m_awready) begin
                    m_awvalid <= 1'b0; n_bursts <= n_bursts + 32'd1; st <= WR;
                end
                WR: begin st <= WD; wc <= cw; end           // local read of the beat's words issued (l_ra = la_r)
                WD: if (!m_wvalid) begin
                    m_wdata <= l_rd << (32 * sh);
                    m_wstrb <= wsb;
                    m_wvalid <= 1'b1; m_wlast <= (beat + 16'd1 == blen);
                end else if (m_wready) begin
                    m_wvalid <= 1'b0; m_wlast <= 1'b0; beat <= beat + 16'd1;
                    la_r <= la_r + 16'(wc); rw <= rw - 17'(wc); first <= 1'b0; wburst <= wburst + 17'(wc);
                    st <= (beat + 16'd1 == blen) ? B : WR;
                end
                B: if (m_bvalid) begin
                    if (m_bresp[1]) begin err <= (m_bresp == 2'b11) ? 3'd4 : 3'd3; done <= 1'b1; st <= I; end
                    else begin
                        moved <= moved + 16'(wburst);
                        ea <= ea + 32'(blen) * 32'(NB); lb <= lb - 17'(blen);
                        if (lb == 17'(blen)) begin done <= 1'b1; st <= I; end
                        else st <= AW;
                    end
                end
                default: st <= I;
            endcase
        end
    end
`ifdef FORMAL
    // rtl/formal/fv_dma_w.ys: AXI master properties (as rtl/vz_dma_mo.sv), beat alignment, strobes inside the
    // transfer, outstanding bound, local writes never beyond the transfer, for any slave that only returns R beats
    // for accepted bursts.
    logic        f_past, f_arv, f_arr, f_awv, f_awr, f_wv, f_wr, f_wl;
    logic [31:0] f_ara, f_awa;
    logic [DW-1:0] f_wd;
    logic [DW/8-1:0] f_ws;
    logic [7:0]  f_arl, f_awl;
    logic [15:0] f_loc, f_len;
    initial f_past = 1'b0;
    always_ff @(posedge clk) begin
        f_past <= 1'b1;
        f_arv <= m_arvalid; f_arr <= m_arready; f_ara <= m_araddr; f_arl <= m_arlen;
        f_awv <= m_awvalid; f_awr <= m_awready; f_awa <= m_awaddr; f_awl <= m_awlen;
        f_wv <= m_wvalid; f_wr <= m_wready; f_wd <= m_wdata; f_ws <= m_wstrb; f_wl <= m_wlast;
        if (st == I && start) begin f_loc <= loc; f_len <= len; end
    end
    always_comb begin
        assume (!m_rvalid || (st == AR && outst != '0));                // slave: R only for an accepted burst
        if (f_past && rst_n) begin
            if (f_arv && !f_arr) assert (m_arvalid && m_araddr == f_ara && m_arlen == f_arl);
            if (f_awv && !f_awr) assert (m_awvalid && m_awaddr == f_awa && m_awlen == f_awl);
            if (f_wv && !f_wr)   assert (m_wvalid && m_wdata == f_wd && m_wstrb == f_ws && m_wlast == f_wl);
            if (m_arvalid && !f_arv) assert (!rerr && 32'(outst) < OUTS);
            // local writes stay inside [loc, loc + len)
            if (l_we && st == AR) assert (l_wa >= f_loc && 32'(l_wa) + 32'(l_wcnt) <= 32'(f_loc) + 32'(f_len));
            if (st != I) assert (32'(la_r) + 32'(rw) == 32'(f_loc) + 32'(f_len) && la_r >= f_loc);
        end
        // helper invariants (inductive strengthening): the local window, and the beats still to send in a write cover
        // exactly the words still to send
        if (st != I) assert (32'(la_r) + 32'(rw) <= 32'(1 << LAW) && 32'(f_loc) + 32'(f_len) <= 32'(1 << LAW));
        if (st == AW) assert (((32'(sh) + 32'(rw) + 32'(WN - 1)) >> OB) == 32'(lb) && rw != 17'd0);
        if (st == WR || st == WD) assert (((32'(sh) + 32'(rw) + 32'(WN - 1)) >> OB) == 32'(lb) - 32'(beat) && rw != 17'd0);
        if (st == WD) assert (wc == cw && wc != 5'd0);
        if (st == B)  assert (((32'(sh) + 32'(rw) + 32'(WN - 1)) >> OB) == 32'(lb) - 32'(blen));
        if (st == AW || st == WR || st == WD || st == B) assert (!first || 32'(o0) + 32'(rw) > 32'd0);
        if (m_arvalid) begin
            assert (32'(m_arlen) < MAXB);
            assert (32'(m_araddr[11:0]) + (32'(m_arlen) + 1) * NB <= 32'h1000);
            assert (m_araddr[BB-1:0] == '0);
            assert (st == AR && 16'(m_arlen) + 16'd1 == blen && 17'(blen) <= lb);
        end
        if (m_awvalid) begin
            assert (32'(m_awlen) < MAXB);
            assert (32'(m_awaddr[11:0]) + (32'(m_awlen) + 1) * NB <= 32'h1000);
            assert (m_awaddr[BB-1:0] == '0);
            assert (st == AW && m_awaddr == ea && 16'(m_awlen) + 16'd1 == blen && 17'(blen) <= lb);
        end
        if (m_wvalid) assert (st == WD && beat < blen && m_wlast == (beat + 16'd1 == blen) && m_wstrb != '0);
        if (l_we) assert (st == AR && !stopw && l_wcnt != 5'd0 && 32'(l_wcnt) <= WN);
        assert (32'(outst) <= OUTS);
        if (st != AR) assert (outst == '0);
        if (st != I) assert (ea[BB-1:0] == '0);
        if (st == AW) assert (nb != 17'd0 && lb != 17'd0);
        if (st == WR || st == WD || st == B) assert (blen != 16'd0 && 17'(blen) <= lb && 32'(blen) <= MAXB);
        if (st == WR || st == WD) assert (beat < blen);
        if (st == B) assert (beat == blen);
        if (m_arvalid) assert (blen != 16'd0 && 32'(blen) <= MAXB && m_araddr == ea);
        if (m_arvalid) assert (32'(outst) < OUTS);
        if (stopw || bad) assert (rerr);
        if (st == AR && lb != 17'd0) assert (nb != 17'd0);
        assert (!(m_arvalid && m_awvalid));
        assert (st <= B && st != 3'd2);
    end
`endif
endmodule
