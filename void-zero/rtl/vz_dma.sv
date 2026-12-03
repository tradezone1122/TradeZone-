// VOID ZERO RTL — H7 DMA engine: AXI4 master (32-bit data) moving words between external memory (DDR / HBM / a
// PCIe BAR behind an interconnect) and an on-chip word memory (the engine / VPU data memory, rtl/vz_engine.sv h_* port).
//
// Descriptor (start): dir 0 = external -> local (AXI reads), 1 = local -> external (AXI writes); ext = byte address
// (4-byte aligned); loc = local word address; len = words.
// Bursts: INCR, size 4 bytes, at most MAXB beats, never crossing a 4 KB boundary (AXI rule), one burst outstanding.
// Errors (err, done pulses; the transfer stops at the failing burst; `moved` = words completed before it):
//   1 unaligned ext address   2 len zero   3 SLVERR response   4 DECERR response   5 local window exceeded
//   6 ext address range wraps past 2^32
// A failing READ burst may already have written its beats to the local memory (they are not counted in `moved`).
// Reads: RREADY is always 1 (one beat per cycle into the local write port). Writes: local read (1 cycle) then the W beat
// (held until WREADY): at most one beat every 2 cycles. HDL simulation: no clock / bandwidth figure is claimed.
module vz_dma #(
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
    localparam logic [2:0] I = 3'd0, AR = 3'd1, RD = 3'd2, AW = 3'd3, WR = 3'd4, WD = 3'd5, B = 3'd6;
    logic [2:0]  st;
    logic [31:0] ea;                     // next external byte address
    logic [15:0] la, left, beat, blen;
    logic [1:0]  resp;                   // worst response of the current read burst
    assign busy = (st != I);
    assign m_arsize = 3'd2; assign m_arburst = 2'b01; assign m_awsize = 3'd2; assign m_awburst = 2'b01;
    assign m_wstrb = 4'hF;
    assign m_rready = (st == RD);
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
        l_we = 1'b0; l_wa = 16'(la + beat); l_wd = m_rdata;
        if (st == RD && m_rvalid) l_we = 1'b1;
        l_ra = 16'(la + beat);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= I; done <= 1'b0; err <= '0; moved <= '0; n_bursts <= '0; ea <= '0; la <= '0; left <= '0;
            beat <= '0; blen <= '0; resp <= '0;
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
                        ea <= ext; la <= loc; left <= len;
                        st <= dir ? AW : AR;
                    end
                end
                AR: if (!m_arvalid) begin
                    m_araddr <= ea; m_arlen <= 8'(nb - 16'd1); m_arvalid <= 1'b1; blen <= nb; beat <= '0; resp <= 2'b00;
                end else if (m_arready) begin
                    m_arvalid <= 1'b0; n_bursts <= n_bursts + 32'd1; st <= RD;
                end
                RD: if (m_rvalid) begin
                    if (m_rresp[1] && resp == 2'b00) resp <= m_rresp;
                    beat <= beat + 16'd1;
                    if (m_rlast || beat + 16'd1 == blen) begin
                        if (m_rresp[1] || resp != 2'b00) begin
                            err <= ((resp != 2'b00 ? resp : m_rresp) == 2'b11) ? 3'd4 : 3'd3;
                            done <= 1'b1; st <= I;
                        end else begin
                            moved <= moved + blen;
                            ea <= ea + {14'b0, blen, 2'b00}; la <= la + blen; left <= left - blen;
                            if (left == blen) begin done <= 1'b1; st <= I; end
                            else st <= AR;
                        end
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
    // H9 AXI master properties (rtl/formal/run_formal.sh), for ANY slave behaviour (all AXI inputs unconstrained)
    logic        f_past;
    logic        f_arv, f_arr, f_awv, f_awr, f_wv, f_wr;
    logic [31:0] f_ara, f_awa, f_wd;
    logic [7:0]  f_arl, f_awl;
    logic        f_wl;
    initial f_past = 1'b0;
    always_ff @(posedge clk) begin
        f_past <= 1'b1;
        f_arv <= m_arvalid; f_arr <= m_arready; f_ara <= m_araddr; f_arl <= m_arlen;
        f_awv <= m_awvalid; f_awr <= m_awready; f_awa <= m_awaddr; f_awl <= m_awlen;
        f_wv <= m_wvalid; f_wr <= m_wready; f_wd <= m_wdata; f_wl <= m_wlast;
    end
    always_comb begin
        if (f_past && rst_n) begin                                                    // VALID stays, payload stable
            if (f_arv && !f_arr) assert (m_arvalid && m_araddr == f_ara && m_arlen == f_arl);
            if (f_awv && !f_awr) assert (m_awvalid && m_awaddr == f_awa && m_awlen == f_awl);
            if (f_wv && !f_wr)   assert (m_wvalid && m_wdata == f_wd && m_wlast == f_wl);
        end
        if (m_arvalid) begin
            assert (32'(m_arlen) < MAXB);                                             // burst length
            assert (32'(m_araddr[11:0]) + (32'(m_arlen) + 1) * 4 <= 32'h1000);        // no 4 KB crossing
            assert (m_araddr[1:0] == 2'b00);
            assert (st == AR && m_araddr == ea && 16'(m_arlen) + 16'd1 == blen && blen <= left);   // helper invariants
        end
        if (m_awvalid) begin
            assert (32'(m_awlen) < MAXB);
            assert (32'(m_awaddr[11:0]) + (32'(m_awlen) + 1) * 4 <= 32'h1000);
            assert (st == AW && m_awaddr == ea && 16'(m_awlen) + 16'd1 == blen && blen <= left);
        end
        if (m_wvalid) assert (st == WD && beat < blen && m_wlast == (beat + 16'd1 == blen));   // WLAST on the last beat
        if (st != I) assert (ea[1:0] == 2'b00 && left != 16'd0);
        if (st == AR || st == AW) assert (nb != 16'd0);
        if (st == RD || st == WR || st == WD || st == B) assert (blen != 16'd0 && blen <= left && 32'(blen) <= MAXB);
        if (st == RD || st == WR || st == WD) assert (beat < blen);
        if (st == B) assert (beat == blen);
        assert (!(m_arvalid && m_awvalid));                                            // one burst at a time
        assert (st <= B);
    end
`endif
endmodule
